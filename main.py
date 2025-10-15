import os
import re
import json
import time
import math
import httpx
import urllib3
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from openai import OpenAI


IN_XLSX = Path("data_dictionary.xlsx") # 입력 엑셀
OUT_XLSX = Path("data_dictionary_with_desc.xlsx") # 출력 엑셀


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
BASE_URL = "https://api-ssd5-bot.narrans.samsungds.net"
API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJleHAiOjI1NTYxNDM5OTksImtleSI6Imh5cGVyLnBhcmsifQ.7-ihE0ifcM1eB2czj1PYkkEuYL1BZyKhyq_ByvVST54"
if not API_KEY:
    raise RuntimeError("NARRANS_API_KEY env var not set")

client = OpenAI(
    base_url=f"{BASE_URL}/v1",
    api_key=API_KEY,
    http_client=httpx.Client(verify=False)
    )

MODEL = "CodeNarrans"
RETRY = 3
RETRY_BACKOFF = 2.0


DEFINE_LINE_RE = re.compile(r'^\s*#\sdefine\b', re.M)
ENUM_BLOCK_RE = re.compile(r'\benum\b(?:\s+class)?[^{};]{(?P<body>.?)}\s;', re.S)
STRUCT_BLOCK_RE= re.compile(r'\b(struct|union)\b[^{};]{(?P<body>.?)}\s*;', re.S)
TYPEDEF_RE = re.compile(r'^\stypedef\b', re.M)
ENUM_ITEM_SPLIT_RE = re.compile(r',')
ENUM_ITEM_CLEAN_RE = re.compile(r'//.*?$|/\*.*?\*/', re.S | re.M)
STRUCT_FIELDS_RE = re.compile(r'([^;{}]+);\s')
VAR_DECL_RE = re.compile(r'^\s*([A-Za-z_][\w\s*:&<>,]+?)\s+([A-Za-z_]\w*)(\s*[^]+])?\s*(=\s*[^;]+)?\s*;\s*$')


def is_define(content: str) -> bool:
    return bool(DEFINE_LINE_RE.search(content))

def find_enum_blocks(content: str) -> List[str]:
    return [m.group(0) for m in ENUM_BLOCK_RE.finditer(content)]

def find_struct_blocks(content: str) -> List[Tuple[str, str]]:
    blocks = []
    for m in STRUCT_BLOCK_RE.finditer(content):
        whole = m.group(0)
        kind = 'struct' if 'struct' in whole.split('{',1)[0] else 'union'
        blocks.append((kind, whole))
    return blocks


def extract_enum_items(enum_block: str) -> List[str]:
    m = ENUM_BLOCK_RE.search(enum_block)
    if not m:
        return []
    body = m.group('body')
    body = ENUM_ITEM_CLEAN_RE.sub('', body)
    raw_items = [x.strip() for x in ENUM_ITEM_SPLIT_RE.split(body)]
    items = []
    for it in raw_items:
        it = it.strip()
        if not it:
            continue
        it = it.split('=')[0].strip()
        it = re.sub(r'\s+$', '', it)
        m2 = re.match(r'([A-Za-z_]\w*)', it)
        if m2:
            items.append(m2.group(1))
    return items

def extract_struct_fields(struct_block: str) -> List[Tuple[str, str]]:
    m = re.search(r'\{(.*)\}', struct_block, re.S)
    if not m:
        return []
    body = m.group(1)
    body = re.sub(r'//.*?$', '', body, flags=re.M)
    body = re.sub(r'/\*.*?\*/', '', body, flags=re.S)
    fields: List[Tuple[str, str]] = []
    for m2 in STRUCT_FIELDS_RE.finditer(body):
        line = m2.group(1).strip()
        if not line or line.startswith('#'):
            continue
        if ',' in line and '(' not in line and ')' not in line:
            continue
        if '(' in line and ')' in line:
            continue
        m3 = VAR_DECL_RE.match(line + ';')
        if not m3:
            continue
        ty  = m3.group(1).strip()
        nm  = m3.group(2).strip()
        arr = (m3.group(3) or '').strip()
        if arr:
            nm = nm + arr
        fields.append((nm, ty))
    return fields

def split_source(source: str) -> Tuple[str, str]:
    """ 'Component.Unit' → (Component, Unit). 그 외 라벨은 ('', source) """
    if '.' in source:
        comp, unit = source.split('.', 1)
        return comp.strip(), unit.strip()
    return '', source.strip()
# ──────── 프롬프트 생성 ────────
EXAMPLES = """
You are an expert firmware documentation assistant. Write concise, clear, single-sentence descriptions in English.

Examples:
- enum NVMeCommandSet { eNVMeCommandSet_Admin, eNVMeCommandSet_User };
  →
  - eNVMeCommandSet_Admin: Represents the NVMe Admin command set.
  - eNVMeCommandSet_User: Represents the NVMe User command set.

- struct NVMeAsyncEventMetaContext {
    UINT32 nSignature;
    AsynchronousEventConfiguration stAsyncEventConfiguration;
    UINT8 anReserved[56];
  };
  →
  - nSignature: 32-bit identifier for the asynchronous event context.
  - stAsyncEventConfiguration: Stores the asynchronous event configuration settings.
  - anReserved: 56-byte reserved space for future use.

- #define HAL_SIZE_TCM_PACKET_LOGGER (0x00001C00) // 7KB
  →
  Defines the TCM packet logger size as 0x1C00 (7KB).

- UINT8 nEventReqCounter;
  (Context: NVMeAsynchronousEventRequestTask)
  →
  8-bit unsigned integer counting event requests in NVMeAsynchronousEventRequestTask.
"""

def build_prompt_for_enum(source, param, dtype, content, items):
    comp, unit = split_source(source)
    ctx = f"Component: {comp} | Unit: {unit}" if comp else f"Context: {unit}"
    item_list = "\n".join(f"- {it}" for it in items)
    return f"""{EXAMPLES}\n\n{ctx}\nEnum:\n\n{content}\n\nItems:\n{item_list}\nRespond ONLY with bullets in the format:\n- <item>: <description>"""

def build_prompt_for_struct(source, param, dtype, content, fields):
    comp, unit = split_source(source)
    ctx = f"Component: {comp} | Unit: {unit}" if comp else f"Context: {unit}"
    field_list = "\n".join(f"- {nm} ({ty})" for nm, ty in fields)
    return f"""{EXAMPLES}\n\n{ctx}\nStruct:\n\n{content}\n\nFields:\n{field_list}\nRespond ONLY with bullets in the format:\n- <field>: <description>"""

def build_prompt_for_define(source, param, dtype, content):
    comp, unit = split_source(source)
    ctx = f"(Component: {comp}, Unit: {unit})" if comp else f"({unit})"
    return f"""{EXAMPLES}\nContext: {ctx}\nDefine:\n\n{content}\n\nRespond with one concise sentence."""

def build_prompt_for_variable(source, param, dtype, content):
    comp, unit = split_source(source)
    ctx = f"(Component: {comp}, Unit: {unit})" if comp else f"({unit})"
    return f"""{EXAMPLES}\nContext: {ctx}\nDeclaration:\n\n{content}\n\nRespond with one concise sentence."""


def call_llm(prompt: str) -> str:
    last_err = None
    for i in range(RETRY):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role":"user","content":prompt}],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            last_err = e
            time.sleep(RETRY_BACKOFF ** i)
    raise RuntimeError(f"LLM request failed: {last_err}")


def classify_and_prompt(row: Dict) -> Optional[str]:
    source = str(row.get("Source","")).strip()
    param  = str(row.get("Parameter Name","")).strip()
    dtype  = str(row.get("Data Type","")).strip()
    content= str(row.get("Content","")).strip()
    if not content:
        return None

    enums = find_enum_blocks(content)
    if enums:
        items = extract_enum_items(enums[0])
        if items:
            return build_prompt_for_enum(source, param, "enum", content, items)

    sblocks = find_struct_blocks(content)
    if sblocks:
        kind, block = sblocks[0]
        fields = extract_struct_fields(block)
        if fields:
            return build_prompt_for_struct(source, param, kind, content, fields)

    if is_define(content):
        return build_prompt_for_define(source, param, "Macro", content)

    if VAR_DECL_RE.match(content.strip().splitlines()[-1].strip() + (';' if not content.strip().endswith(';') else '')):
        return build_prompt_for_variable(source, param, dtype, content)

    if TYPEDEF_RE.search(content):
        comp, unit = split_source(source)
        ctx = f"(Component: {comp}, Unit: {unit})" if comp else f"({unit})"
        return f"""{EXAMPLES}\nContext: {ctx}\nTypedef:\n```\n{content}\n```\nRespond with one concise sentence."""

    return None
def main():
    if not IN_XLSX.exists():
        raise FileNotFoundError(f"Input Excel not found: {IN_XLSX}")

    df = pd.read_excel(IN_XLSX, sheet_name=0)
    required = ["Source", "Parameter Name", "Data Type", "Content"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    cache: Dict[str, str] = {}
    descriptions: List[str] = []

    for idx, row in df.iterrows():
        key = json.dumps({
            "source": row["Source"],
            "param": row["Parameter Name"],
            "dtype": row["Data Type"],
            "content": row["Content"]
        }, sort_keys=True)

        if key in cache:
            descriptions.append(cache[key])
            continue

        prompt = classify_and_prompt(row)
        if not prompt:
            descriptions.append("")
            cache[key] = ""
            continue

        try:
            desc = call_llm(prompt)
        except Exception as e:
            desc = f"(LLM error: {e})"

        descriptions.append(desc)
        cache[key] = desc

    df["Description"] = descriptions
    df.to_excel(OUT_XLSX, index=False)
    print(f"OK: wrote {OUT_XLSX.resolve()}")

if __name__ == "__main__":
    main()