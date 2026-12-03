"""V29: read the measurement TXT and generate LaTeX tables and results."""

from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
BUILD.mkdir(exist_ok=True)
SERIES = {
    "rot": ("BB84 ohne Eve", "Red", "rot_ohne_eve.txt"),
    "eve_rot": ("BB84 mit Eve", "RedEve", "rot_mit_eve.txt"),
    "zweifarbig": ("Zweifarbig ohne Eve", "Colour", "rot_gruen_ohne_eve.txt"),
    "eve_zweifarbig": ("Zweifarbig mit Eve", "ColourEve", "rot_gruen_mit_eve.txt"),
}


def trit(basis, bit, colour):
    """Table 2 of the manual; D denotes the unused/decoy state."""
    return {
        ("+", "r", 0): "0", ("+", "r", 1): "1", ("+", "g", 0): "2",
        ("x", "g", 0): "0", ("x", "g", 1): "1", ("x", "r", 0): "2",
    }.get((basis, colour, int(bit)), "D")


def percent(value):
    return rf"\qty{{{100 * value:.1f}}}{{\percent}}"


def basis_tex(value):
    return r"\mathord{\times}" if value == "x" else r"\mathord{+}"


def state_tex(basis, bit, colour=""):
    return "$" + colour + basis_tex(basis) + str(bit) + "$"


def table_file(name, caption, label, headers, rows, *, blocks=1):
    """Consecutive column blocks keep the raw tables short and readable."""
    width = len(headers)
    if blocks > 1:
        height = (len(rows) + blocks - 1) // blocks
        rows = [sum((rows[j] if j < len(rows) else [""] * width
                     for j in range(i, height * blocks, height)), [])
                for i in range(height)]
        headers = headers * blocks
    spec = " | ".join([" ".join(["c"] * width)] * blocks)
    lines = [r"\begin{table}[H]", r"\centering",
             r"\small",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tblr}}{{colspec={{{spec}}}, rowsep=1pt, colsep=1.9pt}}",
             r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines += [r"\bottomrule", r"\end{tblr}", r"\end{table}"]
    (BUILD / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


results = {}
macros = []
for name, (title, prefix, filename) in SERIES.items():
    colour = "zweifarbig" in name
    raw = np.genfromtxt(
        ROOT / "data" / filename, dtype=None, encoding="utf-8",
        names="nr,basis_A,bit_A," + ("farbe," if colour else "")
              + "basis_E,basis_B,bit_B,ausschluss",
    )
    assert np.array_equal(raw["nr"], np.arange(1, len(raw) + 1))
    eve = name.startswith("eve_")
    if colour:
        invalid = [trit(r["basis_A"], r["bit_A"], r["farbe"]) == "D" for r in raw]
        assert np.array_equal(invalid, raw["ausschluss"].astype(bool))
    rows = raw[raw["ausschluss"] == 0]
    if colour:
        rows["nr"] = np.arange(1, len(rows) + 1)
    matched = rows[rows["basis_A"] == rows["basis_B"]]
    decoy_ids = [int(r["nr"]) for r in matched if colour and
                 trit(r["basis_B"], r["bit_B"], r["farbe"]) == "D"]
    valid = [r for r in matched if int(r["nr"]) not in decoy_ids]
    errors = [int(r["nr"]) for r in valid if r["bit_A"] != r["bit_B"]]
    n, d, k = len(matched), len(decoy_ids), len(errors)
    q, f = k / len(valid), d / n
    results[name] = dict(raw=len(raw), excluded=len(raw) - len(rows), sent=len(rows),
                         matched=n, decoys=d, errors=k, error_ids=errors,
                         decoy_ids=decoy_ids, qber=q,
                         decoy_fraction=f,
                         alice_key="".join(str(r["bit_A"]) for r in matched),
                         bob_key="".join(str(r["bit_B"]) for r in matched))
    out = results[name]
    for suffix, value in [("Matched", n), ("Errors", k), ("Decoys", d),
                          ("Valid", len(valid)), ("Qber", percent(q)),
                          ("DecoyFraction", percent(f))]:
        macros.append(rf"\newcommand{{\v{prefix}{suffix}}}{{{value}}}")
    headers = ["Nr.", "$A$"] + (["$E$"] if eve else []) + ["$B$", "Status"]
    values = []
    for row in rows:
        wavelength = str(row["farbe"]) if colour else ""
        mark = "--"
        if row["basis_A"] == row["basis_B"]:
            mark = "$D$" if int(row["nr"]) in decoy_ids else (
                "$F$" if int(row["nr"]) in errors else r"$\checkmark$")
        values.append([str(row["nr"]), state_tex(row["basis_A"], row["bit_A"], wavelength)]
                      + (["$" + basis_tex(row["basis_E"]) + "$"] if eve else [])
                      + [state_tex(row["basis_B"], row["bit_B"], wavelength), mark])
    caption = (title +
               r". $A$: Alice, $B$: Bob. Status: -- verworfen wegen verschiedener Basen, "
               r"$\checkmark$ übernommen und richtig, $F$ übernommen und falsch."
               + (r" $D$: Bob-Decoy (kein Schlüsselbit)." if colour else "")
               + (r" $E$ bezeichnet Eves Messbasis." if eve else "")
               + (r" Alice-Decoys ausgelassen. Bobs Farbe wie bei Alice angenommen." if colour else ""))
    if colour:
        caption = ("BB84 " + ("mit Eve" if eve else "ohne Eve")
                   + r" und mit Decoy-Zuständen. $A$: Alice, $B$: Bob. "
                   + (r"$E$: Eves Messbasis. " if eve else "")
                   + r"Status: -- verworfen wegen verschiedener Basen, "
                   r"$\checkmark$ übernommen und richtig, $F$ übernommen und falsch, "
                   r"$D$ Decoy-Zustand.")
    table_file(f"table_{name}.tex", caption,
               "tab:v29-" + name.replace("_", "-"), headers, values, blocks=4)

macros.append(r"\newcommand{\vKey}{" + results["rot"]["alice_key"] + "}")

# The appended manual uses A=0,...,Z=25 in five bits. Four letters use 20 key bits.
message = "ATOM"
plain = "".join(f"{ord(letter) - ord('A'):05b}" for letter in message)
key_a = results["rot"]["alice_key"][:len(plain)]
key_b = results["rot"]["bob_key"][:len(plain)]
assert len(key_a) == len(plain) and key_a == key_b
cipher = "".join(str(int(a) ^ int(b)) for a, b in zip(plain, key_a))
decoded = "".join(str(int(a) ^ int(b)) for a, b in zip(cipher, key_b))
recovered = "".join(chr(int(decoded[i:i+5], 2) + ord('A')) for i in range(0, len(decoded), 5))
assert recovered == message
otp_rows = []
for label, bits in [("Klartext $m$", plain), ("Alice-Schlüssel $k_A$", key_a),
                    ("Chiffrat $c$", cipher), ("Bob-Schlüssel $k_B$", key_b),
                    ("Entschlüsselt $m'$", decoded)]:
    otp_rows.append([label] + [r"\texttt{" + bits[i:i+5] + "}" for i in range(0, len(bits), 5)])
table_file("table_message.tex", r"Ver- und Entschlüsselung von \enquote{ATOM} "
           r"mit dem gesiebten Schlüssel als One-Time-Pad. Die Bitcodierung ist der Versuchsanleitung \cite{Anleitung_v29} entnommen.",
           "tab:v29-message", ["", *message], otp_rows)
results["message"] = dict(plaintext=message, bits=plain, key=key_a, ciphertext=cipher, decrypted=recovered)
(BUILD / "results.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
(BUILD / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(results, indent=2, ensure_ascii=False))
