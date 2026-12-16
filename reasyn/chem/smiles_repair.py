# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Repair decoded building-block SMILES that RDKit rejects.

Retrieval only uses the decoded building block's fingerprint and always returns catalog
building blocks, so a repair just has to put the fingerprint near the block the model meant;
the repaired molecule itself never enters a synthesis route.
"""

import itertools
import re

from rdkit import Chem, rdBase

_TOKEN = re.compile(r"\[[^\]]*\]|%\d{2}|Br|Cl|[BCNOSPFIbcnosp*]|\d|[()=#\-\\/:~.$]")
_BONDS = set("=#-\\/:~$")
_LOWER_BOND = {Chem.BondType.TRIPLE: Chem.BondType.DOUBLE, Chem.BondType.DOUBLE: Chem.BondType.SINGLE}


def repair_smiles(smiles: str) -> str | None:
    """Return a valid canonical SMILES close to ``smiles``, or ``None`` if it can't be repaired.

    Syntax errors are fixed on the string: a dangling bond or ``(`` at the end is dropped,
    unmatched ``)`` and empty ``()`` are removed, open branches are closed at the end, and ring
    bonds that are opened but never closed are dropped. Chemistry errors reported by
    ``Chem.DetectChemistryProblems`` are fixed on the molecule: an aromatic system that can't be
    kekulized gets an ``[nH]`` (RDKit's "sanifix" recipe), an aromatic atom outside a ring is
    made aliphatic, and an atom over its valence gets a +1 charge (N, P), loses its explicit Hs,
    or has a multiple bond lowered by one order.
    """
    with rdBase.BlockLogs():
        try:
            mol = Chem.MolFromSmiles(smiles, sanitize=False)
            if mol is None:
                fixed = _fix_syntax(smiles)
                mol = Chem.MolFromSmiles(fixed, sanitize=False) if fixed else None
            if mol is None:
                return None
            mol = _fix_chemistry(mol)
            if mol is None or mol.GetNumAtoms() == 0:
                return None
            out = Chem.MolToSmiles(mol)
            return out if Chem.MolFromSmiles(out) is not None else None
        except Exception:  # best effort: a failed repair must not take down the sampling batch
            return None


def _strip_tail(tokens: list[str]) -> None:
    while tokens and (tokens[-1] in _BONDS or tokens[-1] in ("(", ".")):
        tokens.pop()


def _fix_syntax(smiles: str) -> str | None:
    tokens = _TOKEN.findall(smiles)
    if "".join(tokens) != smiles:  # e.g. an unclosed "[" bracket atom
        return None
    _strip_tail(tokens)

    out, depth = [], 0
    for t in tokens:
        if t == ")":
            if depth == 0:
                continue
            depth -= 1
            if out[-1] == "(":
                out.pop()
                continue
        elif t == "(":
            depth += 1
        out.append(t)
    out += [")"] * depth

    open_at = {}
    for i, t in enumerate(out):
        if t[0].isdigit() or t[0] == "%":
            if t in open_at:
                del open_at[t]
            else:
                open_at[t] = i
    drop = set(open_at.values())
    drop |= {i - 1 for i in open_at.values() if i > 0 and out[i - 1] in _BONDS}
    out = [t for i, t in enumerate(out) if i not in drop]
    _strip_tail(out)
    return "".join(out)


def _fix_chemistry(mol: Chem.Mol, max_fixes: int = 10) -> Chem.Mol | None:
    rw = Chem.RWMol(mol)
    for _ in range(max_fixes):
        rw.UpdatePropertyCache(strict=False)
        problems = Chem.DetectChemistryProblems(rw)
        if not problems:
            break
        problem = problems[0]
        kind = problem.GetType()
        if kind == "KekulizeException":
            rw = _add_pyrrole_h(rw, problem.GetAtomIndices())
            if rw is None:
                return None
        elif kind == "AtomKekulizeException":
            _make_aliphatic(rw.GetAtomWithIdx(problem.GetAtomIdx()))
        elif kind == "AtomValenceException":
            if not _reduce_valence(rw.GetAtomWithIdx(problem.GetAtomIdx())):
                return None
        else:
            return None
    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return None
    return rw


def _add_pyrrole_h(mol: Chem.RWMol, atom_idxs) -> Chem.RWMol | None:
    candidates = [
        i for i in atom_idxs
        if (a := mol.GetAtomWithIdx(i)).GetAtomicNum() == 7 and a.GetIsAromatic()
        and a.GetFormalCharge() == 0 and a.GetTotalNumHs() == 0 and a.GetDegree() == 2
    ]
    for n in (1, 2):
        for combo in itertools.combinations(candidates, n):
            trial = Chem.RWMol(mol)
            for i in combo:
                atom = trial.GetAtomWithIdx(i)
                atom.SetNumExplicitHs(1)
                atom.SetNoImplicit(True)
            if not any(p.GetType() == "KekulizeException" for p in Chem.DetectChemistryProblems(trial)):
                return trial
    return None


def _make_aliphatic(atom: Chem.Atom) -> None:
    atom.SetIsAromatic(False)
    for bond in atom.GetBonds():
        if bond.GetIsAromatic() or bond.GetBondType() == Chem.BondType.AROMATIC:
            bond.SetIsAromatic(False)
            bond.SetBondType(Chem.BondType.SINGLE)


def _reduce_valence(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() in (7, 15) and atom.GetFormalCharge() == 0:
        atom.SetFormalCharge(1)
        return True
    if atom.GetNumExplicitHs():
        atom.SetNumExplicitHs(0)
        return True
    multiple = [b for b in atom.GetBonds() if b.GetBondType() in _LOWER_BOND]
    if not multiple:
        return False
    bond = max(multiple, key=lambda b: b.GetBondTypeAsDouble())
    bond.SetBondType(_LOWER_BOND[bond.GetBondType()])
    return True
