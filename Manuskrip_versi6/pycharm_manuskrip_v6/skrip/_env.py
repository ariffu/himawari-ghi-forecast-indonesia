# -*- coding: utf-8 -*-
"""Lingkungan bersama skrip revisi (pycharm_manuskrip_v6). Tidak menulis apa pun di luar folder ini.
Memakai data beku Balai_data_v6_10 dan modul _common/_blockboot dari paper_v2_clpbanten (hanya dibaca)."""
import os, sys
V610 = r"C:\Users\ariff\Documents\Balai_data_v6_10"
os.environ.setdefault("DATA_DIR", os.path.join(V610, "00_data")); os.environ.setdefault("CLEARSKY_DIR", os.path.join(V610, "clearsky"))
os.environ.setdefault("CLP_EKSTRA_DIR", os.path.join(V610, "clp_ekstra")); os.environ.setdefault("FEATSET", "P2F")
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.dirname(HERE); V6 = os.path.dirname(W); ROOT = os.path.dirname(V6)
B = os.path.join(ROOT, "paper_v2_clpbanten"); sys.path.insert(0, B)
import _common  # noqa: E402
_common.DATA = os.path.join(V610, "00_data")
assert _common.FEATSET == "P2F" and _common.CLEARSKY == "IP" and len(_common.P2_AKTIF) == 44
OUT = os.path.join(W, "hasil"); os.makedirs(OUT, exist_ok=True)
SITES = ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E402,F401  (dipakai lgbm()/groups() hasil exec)
_src = open(os.path.join(B, "27_block_bootstrap.py"), encoding="utf-8").read()
exec(_src[_src.index("def lgbm():"):_src.index("def check(")])   # lgbm(), groups() identik tahap 27 / v6_14
__all__ = ["_common", "lgbm", "groups", "OUT", "SITES", "V6", "W", "B", "V610"]
