"""Cleaning rules (country-agnostic core + small packs) and the normalize stage.

Vectorized with polars. The only Python-level work happens on the UNIQUE vocabulary
(a few hundred thousand tokens) and on UNIQUE non-ASCII strings - never per record.

Every record gets several 'views' so later stages can compare what fits best:
  name_norm  all tokens, abbreviations mapped to one short form
  name_core  minus legal forms, honorifics, country words, stopwords, single letters
  name_ns    core with spaces removed (or the website label for 'abc.com' names)
  name_dba   the part after 'dba' / 'trading as' if present
  name_key   typo/transliteration-robust skeleton of the core tokens
  addr_norm  all address tokens (mapped), addr_core without numbers/labels/stopwords
  addr_nums  sorted unique numbers, addr_first first number (house number)
  keys       blocking keys, text: string for the embedding model
"""
import json
import re

import polars as pl
from anyascii import anyascii

from . import config as C
from . import io_utils as io

ORDINAL = re.compile(r"^(\d+)(?:st|nd|rd|th|e|er|eme|ere)$")
TOK = re.compile(r"[a-z0-9]+")       # used by mine.py on individual strings
SEP = "\x01"

LEGAL = {"llc", "inc", "corp", "co", "ltd", "pvt", "llp", "lp", "pc", "plc", "pllc", "group",
         "grp", "sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "sca", "scop", "gie",
         "selarl", "cie", "gmbh", "ag", "bv", "nv", "opc"}
HONOR = {"mr", "mrs", "ms", "smt", "shri", "sri", "shree", "sh", "dr", "messrs"}
COUNTRY_WORDS = {"india", "france", "usa", "bharat"}
NAME_STOP = {"the", "and", "of", "de", "du", "des", "la", "le", "les", "et", "com", "www",
             "net", "org", "a", "an", "l", "d"}
ADDR_LABEL = {"no", "plot", "door", "h", "house", "hno", "dno", "flat", "shop", "unit", "apt",
              "suite", "ste", "bldg", "building", "floor", "fl", "p", "o", "po", "bp", "cedex",
              "bis", "ter", "near", "nr", "opp", "opposite", "behind", "beside", "next", "to",
              "the", "of", "and", "de", "du", "des", "la", "le", "les", "et", "d", "l", "at"}
NAME_DROP = sorted(LEGAL | HONOR | COUNTRY_WORDS | NAME_STOP)
ADDR_DROP = sorted(ADDR_LABEL)
LEGAL_L = sorted(LEGAL)

# Base map: variant -> one SHORT canonical form (short forms avoid St=Street/Saint clashes).
BASE_MAP = {
    "street": "st", "saint": "st", "road": "rd", "avenue": "av", "ave": "av", "drive": "dr",
    "lane": "ln", "court": "ct", "boulevard": "bd", "blvd": "bd", "place": "pl",
    "highway": "hwy", "parkway": "pkwy", "circle": "cir", "terrace": "ter", "trail": "trl",
    "sainte": "ste", "apartment": "apt", "north": "n", "south": "s", "east": "e", "west": "w",
    "rue": "r", "allee": "all", "chemin": "ch", "impasse": "imp", "route": "rte",
    "square": "sq", "faubourg": "fg", "quai": "qu", "residence": "res",
    "limited": "ltd", "private": "pvt", "incorporated": "inc", "corporation": "corp",
    "company": "co", "compagnie": "cie", "first": "1", "second": "2", "third": "3",
    "premier": "1", "orissa": "odisha", "et": "and",
}

_MAP = dict(BASE_MAP)


def load_maps():
    """BASE_MAP plus mapping mined from train pairs (work/maps.json), if present."""
    global _MAP
    m = dict(BASE_MAP)
    p = C.WORK / "maps.json"
    if p.exists():
        m.update(json.loads(p.read_text()))
    _MAP = m
    return m


# ---------------------------------------------------------------- per-token helpers
def canon(tok, cmap, name=False):
    """Canonical form, following up to two map hops (saauth -> south -> s).
    name=True never shortens a word to one character: in train pairs 'North'/'First' stay
    full words in names (~100k times vs ~350 abbreviated), and one-letter tokens are
    dropped from name_core, so North Foods and South Foods would collide."""
    m = ORDINAL.match(tok)
    if m:
        return tok if name and len(m.group(1)) < 2 else m.group(1)
    out = tok
    for _ in range(2):
        nxt = cmap.get(out, out)
        if nxt == out or (name and len(nxt) < 2):
            break
        out = nxt
    return out


def skeleton(tok):
    """Typo/transliteration-robust key: look-alike digits, common digraphs, no inner vowels."""
    if tok.isdigit():
        return tok
    if any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok):
        tok = tok.translate(str.maketrans("01358", "olesb"))
    t = (tok.replace("ph", "f").replace("sh", "s").replace("ch", "c").replace("x", "ks")
         .replace("w", "v").replace("z", "s").replace("q", "k").replace("ck", "k"))
    t = re.sub(r"([bcdfgjklmnpqrstvwxyz])h", r"\1", t)
    t = t[:1] + re.sub(r"[aeiouy]", "", t[1:])
    return re.sub(r"(.)\1+", r"\1", t)


NONLATIN = r"[Ͱ-\U0010FFFF]"   # Greek and beyond; accented Latin (Ínc, Sérvices) is not native


def has_nonlatin(s):
    return any(ord(ch) >= 0x0370 for ch in s)


def fold(s):
    """Single-string version of the cleaning front-end (used by mine.py)."""
    s = re.sub(r"[\u00b0\u00ba\u2116]", "o", str(s))
    s = anyascii(s).lower()
    s = re.sub(r"\b([a-z])\.\s*([a-z])\.\s*([a-z])\.", r"\1\2\3", s)
    return re.sub(r"\b([a-z])\.\s*([a-z])\.", r"\1\2", s)


def transliterate(s: pl.Series) -> pl.Series:
    """anyascii on the UNIQUE non-ASCII strings only (most records are plain ASCII)."""
    s = s.str.replace_all(r"[\u00b0\u00ba\u2116]", "o")   # N° -> no, before anyascii makes it "deg"
    mask = s.str.contains(r"[^\x00-\x7F]")
    if not mask.any():
        return s
    uniq = s.filter(mask).unique().to_list()
    return s.replace({u: anyascii(u) for u in uniq})


def _tokens(col):
    return (col.str.replace_all(r"[^a-z0-9]+", " ").str.strip_chars().str.split(" ")
            .list.eval(pl.element().filter(pl.element().str.len_chars() > 0)))


def _lower(col):
    """Lowercase and collapse dotted acronyms (l.l.c. -> llc, d.b.a. -> dba)."""
    return (col.str.to_lowercase()
            .str.replace_all(r"\b([a-z])\.\s*([a-z])\.\s*([a-z])\.", "${1}${2}${3}")
            .str.replace_all(r"\b([a-z])\.\s*([a-z])\.", "${1}${2}")
            .str.replace_all(r"\bm\s*/\s*s\b", " "))


# ---------------------------------------------------------------- the vectorized clean
def clean_frame(df: pl.DataFrame) -> pl.DataFrame:
    """df: polars frame with entity_id, business_name, business_address, country_key."""
    cmap = _MAP
    keep = ~pl.element().is_in(NAME_DROP) & (pl.element().str.len_chars() > 1)
    nm = df["business_name"].fill_null("")
    ad = df["business_address"].fill_null("")
    t = df.select(
        "entity_id", "country_key",
        pl.Series("name_raw", transliterate(nm)),
        pl.Series("addr_raw", transliterate(ad)),
        nm.str.contains(NONLATIN).alias("is_native"),
    )
    # ---- drop an appended website ('Etf Inc | www.etfinc.com'), split off DBA, clean the address
    t = t.with_columns(
        _lower(pl.col("name_raw"))
        .str.replace(r"\s*\|\s*(?:www\.)?[a-z0-9\-]+(?:\.[a-z0-9\-]+)+\s*$", "")
        .str.replace_all(r"\b(?:dba|d\s*/\s*b\s*/\s*a|t\s*/\s*a|trading as|aka|formerly)\b", SEP)
        .str.split(SEP).alias("_parts"),
        _lower(pl.col("addr_raw"))
        .str.replace_all(r"\b(?:null|none|nan|n\s*/\s*a)\b|#+", " ").alias("_addr"),
    )
    t = t.with_columns(
        (pl.col("_parts").list.len() > 1).alias("is_dba"),
        pl.col("_parts").list.first().alias("_name"),
        pl.col("_parts").list.slice(1).list.join(" ").fill_null("").alias("_dba"),
    ).drop("_parts")
    # ---- website-style names ('globalparshwasys.com') keep only their label.
    # Leading junk and honorifics go first: '>> dentistryhealth.com', 'Mr metrocomponents.com'.
    honor = "|".join(sorted(HONOR))
    t = t.with_columns(
        pl.col("_name").str.replace(r"^[^a-z0-9]+", "").str.replace(rf"^(?:(?:{honor})\b\.?\s*)+", "")
        .str.replace_all(r"\s+", "").str.extract(
            r"^(?:www\.)?([a-z0-9][a-z0-9\-]*)\.(?:com|co\.in|in|net|org|co|fr|us|biz|info|io)$", 1
        ).str.replace_all("-", "").alias("_domain"),
        _tokens(pl.col("_name")).alias("_nt"),
        _tokens(pl.col("_dba")).alias("_dt"),
        _tokens(pl.col("_addr")).alias("_at"),
    )
    # ---- per-token work, on the UNIQUE vocabulary only (names and addresses map differently)
    name_vocab = pl.concat([t["_nt"].explode(), t["_dt"].explode()]).drop_nulls().unique().to_list()
    addr_vocab = t["_at"].explode().drop_nulls().unique().to_list()
    nmap = {v: c for v in name_vocab if (c := canon(v, cmap, name=True)) != v}
    amap = {v: c for v in addr_vocab if (c := canon(v, cmap)) != v}
    t = t.with_columns([pl.col(c).list.eval(pl.element().replace(m))
                        for c, m in (("_nt", nmap), ("_dt", nmap), ("_at", amap)) if m])
    # ---- name views
    t = t.with_columns(
        pl.col("_nt").list.join(" ").alias("name_norm"),
        pl.col("_nt").list.eval(pl.element().filter(keep)).alias("_core"),
        pl.col("_dt").list.eval(pl.element().filter(keep)).alias("_dcore"),
        pl.col("_nt").list.eval(pl.element().filter(pl.element().is_in(LEGAL_L)).unique().sort())
        .list.join(" ").alias("legal"),
    )
    t = t.with_columns(
        pl.when(pl.col("_domain").is_not_null()).then(pl.concat_list("_domain"))
        .otherwise(pl.col("_core")).alias("_core"))
    core_vocab = t["_core"].explode().drop_nulls().unique().to_list()
    skel = {v: skeleton(v) for v in core_vocab}
    # a skeleton key only earns its own blocking key when it differs from the token itself
    skel_key = {v: k for v, k in skel.items() if k != v and len(k) >= 2}
    t = t.with_columns(
        pl.col("_core").list.join(" ").alias("name_core"),
        pl.col("_core").list.join("").alias("name_ns"),
        pl.col("_dcore").list.join(" ").alias("name_dba"),
        pl.col("_core").list.eval(pl.element().replace(skel)).alias("_skel"),
        pl.col("_domain").is_not_null().alias("is_domain"),
    )
    # ---- address views
    e = pl.element()
    street_word = ~e.str.contains(r"[0-9]") & ~e.is_in(ADDR_DROP) & (e.str.len_chars() > 1)
    t = t.with_columns(
        pl.col("_at").list.join(" ").alias("addr_norm"),
        pl.col("_at").list.eval(e.filter(street_word)).alias("_acore"),
        # street = first word AFTER the house number, so 'TX, Cypress, 14411 Lakepointe Ln' and
        # '14411 Lakepointe Ln, Cypress, TX' agree (address parts are often reordered)
        pl.col("_at").list.eval(e.filter(
            street_word & (e.str.contains(r"[0-9]").cast(pl.Int32).cum_sum() > 0))).alias("_after"),
        pl.col("_addr").str.extract_all(r"\d+").list.eval(
            pl.element().str.strip_chars_start("0").replace("", "0")).alias("_nums"),
        (pl.col("_at").list.len() == 0).alias("addr_empty"),
    )
    t = t.with_columns(
        pl.col("_acore").list.join(" ").alias("addr_core"),
        pl.col("_nums").list.unique().list.eval(       # shortest first, then lexical: 1 9 49 51
            pl.element().str.pad_start(12, "0")).list.sort().list.eval(
            pl.element().str.strip_chars_start("0").replace("", "0")).alias("_unums"),
        pl.col("_nums").list.first().fill_null("").alias("addr_first"),
        pl.coalesce(pl.col("_after").list.first(), pl.col("_acore").list.first()).alias("_street"),
    )
    t = t.with_columns(
        pl.col("_unums").list.join(" ").alias("addr_nums"),
        pl.col("_skel").list.join(" ").alias("name_key"),
    )
    # ---- blocking keys + embedding text
    empty = pl.lit([], dtype=pl.List(pl.String))
    t = t.with_columns(
        pl.concat_list(
            pl.col("_core").list.eval("n:" + pl.element()),
            pl.col("_core").list.eval(
                pl.element().replace_strict(skel_key, default=None).drop_nulls()
            ).list.eval("k:" + pl.element()),
            pl.when(pl.col("name_ns").str.len_chars() >= 5)
            .then(pl.concat_list(pl.lit("p:") + pl.col("name_ns").str.slice(0, 7))).otherwise(empty),
            pl.col("_dcore").list.eval("n:" + pl.element()),
            pl.col("_acore").list.eval(
                pl.element().filter(pl.element().str.len_chars() >= 3)).list.eval("a:" + pl.element()),
            pl.col("_unums").list.eval("#:" + pl.element()),
            pl.when((pl.col("addr_first") != "") & pl.col("_street").is_not_null())
            .then(pl.concat_list(pl.lit("f:") + pl.col("addr_first") + pl.lit("_")
                                 + pl.col("_street"))).otherwise(empty),
        ).list.unique().alias("keys"),
        pl.concat_str(
            pl.when(pl.col("name_core").str.len_chars() > 0).then(pl.col("name_core"))
            .otherwise(pl.col("name_norm")), pl.lit(" | "), pl.col("addr_norm")).alias("text"),
    )
    return t.select("entity_id", "country_key", "name_norm", "name_core", "name_ns", "name_dba",
                    "name_key", "legal", "is_domain", "is_native", "is_dba", "addr_norm",
                    "addr_core", "addr_nums", "addr_first", "addr_empty", "keys", "text")


def clean_in_chunks(df: pl.DataFrame, chunk=1_000_000):
    """Chunked so peak memory stays flat no matter how large the file is."""
    if df.height <= chunk:
        return clean_frame(df)
    return pl.concat([clean_frame(df.slice(i, chunk)) for i in range(0, df.height, chunk)])


# ---------------------------------------------------------------- stage: normalize
def normalize_split(split):
    """Writes norm/{split}_{s1|pool}_{country}.parquet plus the name-frequency table.
    train: queries = sampled S1 (fold kept), pool = sampled S2+S3.  test: everything.
    S1 is cleaned in full first so chain frequency counts every S1 record, not just the sample."""
    load_maps()
    sample = io.load_sample() if split == "train" else None
    cols = ["entity_id", "business_name", "business_address", "country_key"]

    s1 = clean_in_chunks(pl.read_parquet(io.raw_path(split, "s1"), columns=cols))
    (s1.group_by(["country_key", "name_core"]).len("name_freq")
     .write_parquet(C.WORK / "norm" / f"{split}_name_freq.parquet"))
    # how common each core-name word is among all S1 names of the country (log per million S1): decoys bring in
    # real common words ('Spices'), typos make rare ones ('Servces'). Per million keeps train and test comparable.
    (s1.select("country_key", pl.col("name_core").str.split(" ").list.unique().alias("t")).explode("t")
     .filter(pl.col("t") != "").group_by("country_key", "t").len("df")
     .join(s1.group_by("country_key").len("n_s1"), on="country_key")
     .select("country_key", "t", (pl.col("df") / pl.col("n_s1") * 1e6).log1p().cast(pl.Float32).alias("lf"))
     .write_parquet(C.WORK / "norm" / f"{split}_tok_freq.parquet"))
    s1 = s1.with_columns(pl.lit("s1").alias("src"))
    if split == "train":
        folds = sample.filter(pl.col("role") == "s1").select("entity_id", "fold")
        s1 = s1.join(folds, on="entity_id", how="inner")
    else:
        s1 = s1.with_columns(pl.lit(-9, dtype=pl.Int8).alias("fold"))
    _write_by_country(s1, split, "s1")

    for src in ("s2", "s3"):
        df = pl.read_parquet(io.raw_path(split, src), columns=cols)
        if split == "train":
            ids = sample.filter(pl.col("role") == "pool").select("entity_id")
            df = df.join(ids, on="entity_id", how="semi")
            if io.decoy_path().exists():
                dec = pl.read_parquet(io.decoy_path()).filter(pl.col("src") == src).select(cols)
                df = pl.concat([df, dec], how="vertical_relaxed")
        out = (clean_in_chunks(df).with_columns(pl.lit(src).alias("src"),
               pl.lit(-2 if split == "train" else -9, dtype=pl.Int8).alias("fold")))
        _write_by_country(out, split, "pool", append=(src == "s3"))


def _write_by_country(df, split, role, append=False):
    for key, g in df.partition_by("country_key", as_dict=True).items():
        c = key[0] if isinstance(key, tuple) else key
        p = io.norm_path(split, role, c)
        if append and p.exists():
            g = pl.concat([pl.read_parquet(p), g])
        g.write_parquet(p)
        print(f"  {split} {role} {c}: {g.height:,}", flush=True)
