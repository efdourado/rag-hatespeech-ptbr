"""Leitura humana que separa ofensa aberta de ofensa escondida.

Entram só comentários que a base já rotula como ofensivos. Aberta é a ofensa que qualquer
pessoa percebe na hora; escondida é a que depende do tom ou de uma referência.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rag_hatespeech_ptbr.data import get_split

SEED = 46

OFFENSE = {
    0: ("não vejo ofensa", "Lendo só isto, não parece ataque a ninguém.", ""),
    1: (
        "aberta",
        (
            "Qualquer pessoa percebe na hora: xingamento (mesmo escrito errado ou censurado), "
            "ameaça ou acusação direta. Se tiver ofensa aberta e deboche juntos, marque 1."
        ),
        "Que burr0, fdp",
    ),
    2: (
        "escondida",
        (
            "Só percebe quem pega o tom ou a referência: deboche, elogio falso, apelido, "
            "indireta, meme."
        ),
        "Parabéns, gênio, acabou com o país",
    ),
    3: ("não sei", "Falta contexto para decidir.", ""),
}

HEADERS = {
    "id": "id (não mexer)",
    "post_de": "post de",
    "comment": "comentário",
    "ofensa": "OFENSA\n" + " · ".join(f"{code} {name}" for code, (name, _, _) in OFFENSE.items()),
    "nota": "nota (opcional)",
}


def draw_batch(frame: pd.DataFrame, split: str, size: int, *, seed: int = SEED) -> pd.DataFrame:
    """Sorteia `size` ofensas da partição; a ordem da planilha também é sorteada."""
    part = get_split(frame, split)
    offensive = part.loc[part.offensive_label.eq(1), ["id", "comment"]].sort_values("id")
    return offensive.sample(n=size, random_state=seed).reset_index(drop=True)


def write_reading_sheet(batch: pd.DataFrame, path: Path) -> None:
    """Planilha cega: nada sobre rótulos, votos ou respostas da IA."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    if path.exists():
        raise FileExistsError(f"{path} já existe; leituras não são sobrescritas.")
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "leitura"
    sheet.append(list(HEADERS.values()))
    for row in batch.itertuples(index=False):
        sheet.append([row.id, row.post_de, row.comment, None, None])
    wrap = Alignment(wrap_text=True, vertical="top")
    for column, width in zip("ABCDE", (10, 18, 90, 34, 40), strict=True):
        sheet.column_dimensions[column].width = width
    for cells in sheet.iter_rows():
        for cell in cells:
            cell.alignment = wrap
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    sheet.row_dimensions[1].height = 50
    options = ",".join(map(str, OFFENSE))
    rule = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
    sheet.add_data_validation(rule)
    rule.add(f"D2:D{len(batch) + 1}")
    sheet.freeze_panes = "A2"

    guide = workbook.create_sheet("guia")
    guide.append(["número", "nome", "quando usar", "exemplo inventado"])
    for cell in guide[1]:
        cell.font = Font(bold=True)
    for code, (name, meaning, example) in OFFENSE.items():
        guide.append([code, name, meaning, example])
    for column, width in zip("ABCD", (10, 20, 80, 50), strict=True):
        guide.column_dimensions[column].width = width
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def load_reading(path: Path) -> pd.DataFrame:
    """Lê uma planilha preenchida; linhas em branco ficam vazias e códigos inválidos param."""
    table = pd.read_excel(path, sheet_name="leitura")
    if len(table.columns) != len(HEADERS):
        raise ValueError(f"{path}: colunas diferentes das esperadas.")
    table.columns = list(HEADERS)
    values = pd.to_numeric(table.ofensa, errors="coerce")
    bad = table.ofensa.notna() & ~values.isin(list(OFFENSE))
    if bad.any():
        raise ValueError(f"{path}: ofensa inválida nas linhas {list(table.index[bad] + 2)}.")
    return table.assign(ofensa=values.astype("Int64"))
