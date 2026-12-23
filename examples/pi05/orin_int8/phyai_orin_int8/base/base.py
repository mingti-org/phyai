from pathlib import Path
from phyai_orin_int8.gemm import gemm as previous

ROOT = Path(__file__).resolve().parent
PREV = previous.ROOT
producer = previous.producer
write_json = producer.write_json
