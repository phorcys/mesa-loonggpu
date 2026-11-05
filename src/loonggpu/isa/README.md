# LG200 shader encoding

The XML generator reads the pinned projection of `code/lg200-instructions.tsv`
and verifies its rows against the seven LG200 instruction family indexes. Each
row carries its machine format, base words, match masks and active operand
layout. Fields outside the parameter mask stay out of the codec. The compiler
generates its C decoder and field accessors from this XML. Historical seed
words remain local lookup keys. The projection stores the LCO identifier in
`mnemonic` and the exact reference spelling in `assembly_name`. Replacing
periods with underscores produces the identifier. Both spellings resolve to
the same opcode, and disassembly uses the reference spelling.

## Review an authority update

Use the u-l-i-g checkout and review its committed instruction registry and
family indexes.

```sh
python3 snapshot_lg200_table.py --source-root /path/to/u-l-i-g --revision <commit>
python3 snapshot_lg200_table.py --source-root /path/to/u-l-i-g --revision <commit> --write
python3 gen_lg200_xml.py --write --strict
python3 gen_lg200_xml.py --check --strict
```

The first command compares the new projection to the pin. Use the write steps
after reviewing the changes. The manifest records the committed instruction
registry, family indexes, encoding and reference chapters with their SHA-256
digests. No rendered documentation site is needed. Normal builds and Meson
checks use the pinned files.

The format IDs, opcode positions and counts come from the machine-format table
in the encoding chapter. The registry supplies each row's base word, masks and
candidate operand layout. The projector retains only fields fully covered by
the parameter mask, and removes reserved bits already covered by fixed bits.
Inactive slots have no generated field accessors.

Both generation paths validate the mask partition, active fields and
carried-over seeds. Every pair of rows in a format must disagree on a shared
fixed bit. A conflict reports both rows and a word that matches them. The strict check also validates the opcode's format
field. The provenance test exercises failed updates using an isolated copy.

## LCO packing choices

The LG200 encoder starts from the exact row base and writes the named
operands. For example, the load_v_tex_mip page gives a high base word of
0x29200000 and names HI[10] as M.un1. LCO writes that field for its
unnormalized texel-fetch form. The independent exact-word regression in
compiler/tests/test_lco_isel.c exercises its coordinates, result and image
descriptor through the production packer.

compiler/lg200-pack-overrides.tsv records the remaining legacy format-wide
writes as individual machine-row and packing-format pairs. The values
preserve code emitted before this migration. Their hardware significance
outside the documented operands remains UNRESOLVED. Opcode generation
checks each value against the named ignored or reserved mask of its row.
LCO checks the completed words against the row base and these overrides
outside the active operand mask. LCO selects output modifiers on register-form v_add.f32. M.mod2 selects
identity, ×2, ×4 or ×0.5. M.clmp1 then clamps to [0, 1] with NaN mapped to
zero. The MIR carries both fields through optimization and packing.
Buffer rows with VQ8 write the index or constant through the generated
field accessor. On the c2, c3 and c4 formatted loads the historical
index in LO[23:16] is print-ignored in the projection and checked against
the IR index. The atomic variants with a constant in that ignored byte
record its bits in the override table. A new variant starts with zero overrides. The buffer, flat and full
check scripts run offline on the same projection.

For the canonical tuple in `lco_pack_fuzz`, the following active fields may
retain their row base. Each listed default is zero. Branches write IO32 and
the conditional GJ8 through the field accessor. Historical buffer index
bytes outside the active mask are covered by the per-variant rules above.

| Field | Producer using the default |
|---|---|
| M.mod2, M.clmp1 | The default tuple uses identity scaling and an unclamped result. |
| X0_1 | Scalar flat and buffer loads use their normal addressing mode. |
| X0_16 | Shared accesses take their byte address from the VGPR. The encoded displacement is zero. |
| M.idxen1, M.offen1 | Each buffer carrier sets the address components it uses. Formatted loads request idxen and ordinary indexed byte loads request offen. |
| M.bl11, M.bl21 | Buffer and texture variants set the line flags required by their carrier. The streamout store sets both. |
| M.na1 | Texture and sampler carriers leave this modifier at its base. |
| M.un1 | A normalized sampler leaves this field at zero. The unnormalized coordinate path and integer mip fetch write it explicitly. |

The encoding check uses the documented literal-to-result vector
`data` in `code/lg200/v_mov_imm_b32.cpp` at u-l-i-g revision
`434af469899fb7fb3f6da3c54769e451c9d303d7`. LCO packs the literal
0x12345678 for v19 and compares both words with an independently laid-out
encoding. For `load_sm_matrix_x1`, the reference case `data-passthrough`
takes an already-read word as its input. The reference's 32-lane CPIPE probe
checks addresses independently by filling LDS with tagged word indices
and guarding the VGPRs after the destination tuple. It covers x1 with
byte strides 0, 4 and 16 and the x2/x4 plane order at stride 4. LCO
programs using other launch shapes need their own address and readback
checks.

A Mesa isaspec decoder trial covered load_v_buff_b32, store_v_buff_b128 and
the i32/i64 buffer atomic add. It decoded the tuple bases, offset and
modifiers and restricted these rows to LG200. Its wildcard pattern issued
a diagnostic for both the ignored i64 address slot and the store packer's
HI[27]. Hidden fields could carry those bits, but refresh would still need
their distinct mask classes, the pack overrides, and a format-scoped
ambiguity check. Keep the existing generated codec for LG200.

The compiler's assembly printer binds the pinned `syntax` operands to the
decoded fields in assembly order. Shader dumps use the row selected by the
packer. For example, `@p2 v_cmp.lt.f32 p1, v4, v5` has a predicate prefix
and a bitmap destination. SIO and jump-stack rows spell the selector
`pj(pN)`. A bare word with multiple format readings lists the candidates.
The MIR dump retains LCO names for pseudos and operand constraints. The
historical seed strings in XML are fixtures for seed lookup.
