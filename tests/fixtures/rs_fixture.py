"""Read reference constants from vendored anofox-regression Rust fixture files.

The files in ``tests/fixtures/anofox_regression_v0_12_2/`` are byte-identical
copies of ``anofox-regression`` tag ``v0.12.2`` (``tests/fixtures/<name>.rs``,
plus ``tests/r_validation_pspline.rs``, ``tests/r_validation_210_part15.rs``,
``tests/r_validation_quantile_predict_interval.rs``, ``tests/r_validation_210_part10.rs``,
``tests/issue205_na_exclude.rs`` and the generators
``tests/r_scripts/generate_<name>_validation.R`` for na_exclude, accuracy, rcs, anova, fastbw, effects, simultaneous, nomogram, pentrace, validate, bootcov, calibrate_cph,
transform and areg), pinned by the SHA-256 digests in
:data:`SHA256`. :func:`load` parses their ``const NAME: [T; N] = [...]``,
``const NAME: T = ...`` and tuple-slice (``&[(..), ..]``) constants into
Python values, so the numbers are read from the upstream text rather than
retyped.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

UPSTREAM_TAG = "anofox-regression v0.12.2"
DIR = Path(__file__).parent / "anofox_regression_v0_12_2"

# Upstream path (relative to the anofox-regression repo at tag v0.12.2) -> sha256.
SHA256 = {
    "tests/fixtures/approx_loo_glm_validation.rs": (
        "6c20c80bcda55d1328444aa99cd2219b7eb77d6d3f17fabf084ce64a7a1b824e"
    ),
    "tests/fixtures/bayesian_validation.rs": (
        "63a9e5613e1db76c7d0a842768ac7db157746e41fbe6bae622d241ad90bee2f5"
    ),
    "tests/fixtures/cluster_validation.rs": (
        "140f74c9b9e6ffdc0a47a5aa3c80e81a6f3c52a223909963b477c275549251c5"
    ),
    "tests/fixtures/cox_validation.rs": (
        "2d0de22ba1d2a7a477c0cb4935329bcf7f78e757342d9c6fe8f1f4a40235df9c"
    ),
    "tests/fixtures/coxdiag_validation.rs": (
        "be4fcd1d5399ee75a6afb01d97784b2c3066860f8c6cb86f2e79422f6ec46a49"
    ),
    "tests/fixtures/covariance_012_validation.rs": (
        "dc2f7570f1d5ae6b6833ca5d50b90eafe6c375f7f1f91e4f9a0ddf5e4a40f1af"
    ),
    "tests/fixtures/glm_vcov_validation.rs": (
        "c4b645cba604c6da204da6517b40099d66185bb757d0cdb32cfbfd285cf7ed08"
    ),
    "tests/fixtures/glmm_nagq_validation.rs": (
        "6e0f791d95b9e64352cd60ce6d9872195ac8aac82fe3ff645dcbd9161bb4d318"
    ),
    "tests/fixtures/glm_weights_validation.rs": (
        "07ebf70122b3030f121cb8e3321eecb6801f6af7d4b1a888e703fbfa1646b0da"
    ),
    "tests/fixtures/huber_joint_validation.rs": (
        "da8ae9361c73da0e7e8047c776f7f65777d9d3f02e925aff6d0bd2764c47c5e0"
    ),
    "tests/fixtures/likelihood_validation.rs": (
        "ed46afd5e95824b55c3c7064fa8de730ae21b7fae5159271a6be90526a1fd30c"
    ),
    "tests/fixtures/anova_validation.rs": (
        "266c60026ca5b2502fca9bd018dd225f593be07b8bef678343f7351ae74163c4"
    ),
    "tests/fixtures/loo_press_validation.rs": (
        "d2abddd3e502c1b3dde73b09a05a7cbb3320c650863973a0f4c5b2472ef3a50d"
    ),
    "tests/fixtures/predict_se_validation.rs": (
        "2c31c2088ace2f750f5c9e25240acc591075d7d85fc8ae8f24366c0acd1d6f0f"
    ),
    "tests/fixtures/quantile_inference_validation.rs": (
        "3a5ffbfac2f97b268ad37af8e5bca83bbac6dd76cae729d616ea4e71c5344a5d"
    ),
    "tests/r_validation_quantile_predict_interval.rs": (
        "2bef0ec4eb14c4f9fb136ada794ef2bf4ae6e7b3f3ab7ccde19871ea654f73b8"
    ),
    "tests/issue205_na_exclude.rs": (
        "068df84a2aefeff0755d734f688c529006c4e8d42ac11b533f7cf2f2eb9b445c"
    ),
    "tests/r_scripts/generate_na_exclude_validation.R": (
        "3186c69cf365899dad0b6e9c174e75390b5c196017701eb2e02f67698c642fa6"
    ),
    "tests/fixtures/quantile_l1_validation.rs": (
        "da48d611c3b82ea91b784bee1f4cee8966c7797c8f45362c7a33feec9fb4c3c8"
    ),
    "tests/r_validation_210_part15.rs": (
        "8af2f1d80f6d1f025dd220a8d51a08e78273ffed35873c1b659c912a579966b9"
    ),
    "tests/r_validation_pspline.rs": (
        "2bf1c066ec9d41536264b44adbd662df8be5c4dd16609b333a0d0f66b37223eb"
    ),
    "tests/fixtures/ordinal_validation.rs": (
        "bbbb6487f07f2d954d89a2893b9ca858dfe689a62c1f06498d3bab4869c81a42"
    ),
    "tests/fixtures/quantile_orm_validation.rs": (
        "10281ef372eec355f78c2d2e8e255766f6e611d9b3841d12b096b86b2ec043d3"
    ),
    "tests/fixtures/po_diagnostics_validation.rs": (
        "49412ac7f2cbe16701cdc93fea5b397fc7a0d0de42ac156d418712f5d884365c"
    ),
    "tests/fixtures/continuation_ratio_validation.rs": (
        "dc23340eb04dd87e6aa8b0f286e2fa640525829b165610e5389a05cfc1597365"
    ),
    "tests/fixtures/gls_validation.rs": (
        "bff16327bb8a17212d104bfdf03ed110e19611454e5ecdd8cc094522bdf90f3f"
    ),
    "tests/fixtures/gls_validation_210.rs": (
        "9ab7a6091ceb3c500809bd9098e966b6096ff9a284b362a754d66575c48b8197"
    ),
    "tests/fixtures/mediation_validation.rs": (
        "7aa1b4d401c0e15a2dcf960616af4e2fecdd750b60c80667420981cd831dd3a7"
    ),
    "tests/r_validation_210_part10.rs": (
        "9f8649995c2d13c5b8cb2057c0d7481e194ddb0e45cbb3b05ffe5cef42ff871f"
    ),
    "tests/fixtures/theil_sen_ci_validation.rs": (
        "9ada420ec5e1ff766382d7939582a3efe318b09cee0d31f1f7c004bcc67baec2"
    ),
    "tests/fixtures/accuracy_validation.rs": (
        "5c823057a1127892aa0ca827867229021d42e0f9b5133618dd9dfa65056e1416"
    ),
    "tests/r_scripts/generate_accuracy_validation.R": (
        "dd5b02fc21250f56634c1bb6f7d77447c3d1ff7d0f5e2db206ba536a9b26edad"
    ),
    "tests/fixtures/rcs_validation.rs": (
        "ae57cd2e7425a5cb79550b9e6f62e45019ff366251b6da6f7732a6a29f771890"
    ),
    "tests/fixtures/transform_validation.rs": (
        "a6281aaef9971731eb47bf5b646009ac0609d61114b518b61b50fd259949b7cb"
    ),
    "tests/fixtures/areg_validation.rs": (
        "4677c6ca99116658fed8a7d332c5e7907a598cb142285b77a0df592ef7dba744"
    ),
    "tests/fixtures/spline_transformer_validation.rs": (
        "4347cb1c6e46feeeb0363cd77cfbd8ec419bd19f324eabd4f400f07f2faa97f3"
    ),
    "tests/r_scripts/generate_rcs_validation.R": (
        "11d549cf7304358e6705fab1e8ec7277812f4918a9d9b3df0022a08c1406a18a"
    ),
    "tests/r_scripts/generate_transform_validation.R": (
        "a80c780abfdf648a16dc90fb58714ed44f443b80ad6be5a0a61ad33c89b64b80"
    ),
    "tests/r_scripts/generate_areg_validation.R": (
        "5eb589a931dd0fc1a21420d1283510f40c281cddb15c071260bd6ab20b057105"
    ),
    "tests/fixtures/fastbw_validation.rs": (
        "4016edf012308d7d5f02bedf1e0a97609e0b00e6986a1fb6cc63b84fefe3b5ac"
    ),
    "tests/r_scripts/generate_anova_validation.R": (
        "34384558d40364937854fb03bd72ddae3008c61771ab669f19278bcfa6307df2"
    ),
    "tests/r_scripts/generate_fastbw_validation.R": (
        "dd1c587d13d687def468802406b9201228312392ebed8fba004bcd86d03a4192"
    ),
    "tests/fixtures/effects_validation.rs": (
        "4862d857640e9cf773b2965ef6955b1f64a0d5d28f1336b3770dacbd4ec9cbc8"
    ),
    "tests/fixtures/simultaneous_validation.rs": (
        "1a36809cdecc0f5b7fadfcdd71ff1f65d3bc2c2ddaef3449383328c755c6de3e"
    ),
    "tests/r_scripts/generate_effects_validation.R": (
        "a13bea25c98734b5a59dfe52a5b007c7bdf4deafa6c34061051755551146cea5"
    ),
    "tests/r_scripts/generate_simultaneous_validation.R": (
        "69382f75db74747f1a2f849562174c92c0bdeb35810a41b91a8028b69d5d84c5"
    ),
    "tests/fixtures/nomogram_validation.rs": (
        "376e351459602b879f1e2d73a1fd097ac7ee692fe44b58baeec0fa54e53e0575"
    ),
    "tests/r_scripts/generate_nomogram_validation.R": (
        "75ab7123569fb6903b875089ca0dcc95a6d337f0bb068e908a561543f2158932"
    ),
    "tests/fixtures/pentrace_validation.rs": (
        "2a5adde13323cb624ef86bbb23a0796f933b4c9d5d3a5b405cea0b68568e1395"
    ),
    "tests/r_scripts/generate_pentrace_validation.R": (
        "b5b426f5ddce48c55a7b00694cec8e39a6795656aa8e2fca4808e9924c24a988"
    ),
    "tests/fixtures/validate_validation.rs": (
        "37385ae864fac45a88f20fa1a8d78a456cc36507ac52923ff52cc1fef7981cd5"
    ),
    "tests/r_scripts/generate_validate_validation.R": (
        "1e8c5f6868ef57c17f903b2e2ad4fcb68cf82519299077109aa468618daa7b69"
    ),
    "tests/fixtures/bootcov_validation.rs": (
        "ef8d6aeb886a7de63c283b390dd225a5e50a711560eded64f56be027315681a9"
    ),
    "tests/r_scripts/generate_bootcov_validation.R": (
        "aa2a16ce831b92fef43f87568f2b66f3390868663742b88dd616e4d10a5c2494"
    ),
    "tests/fixtures/calibrate_cph_validation.rs": (
        "21e03be79005b6f62291e95579c46bc8bf53f2844e3be8061464adf7332bc6b9"
    ),
    "tests/r_scripts/generate_calibrate_cph_validation.R": (
        "495f454d20117052178dac4ca61e56f199cc8ba14d6827b94063094f85ebfd43"
    ),
}

_CONST = re.compile(
    r"^\s*(?:pub\s+)?const\s+([A-Z0-9_]+)\s*:\s*([^=]+?)\s*=\s*(.*?);\s*$",
    re.MULTILINE | re.DOTALL,
)


def path(name: str) -> Path:
    """Local path of the vendored copy of upstream file ``name`` (basename)."""
    return DIR / name


def sha256(name: str) -> str:
    return hashlib.sha256(path(name).read_bytes()).hexdigest()


def _to_python(expr: str):
    """Evaluate a Rust literal (number, bool, array, tuple, slice) as Python."""
    text = expr.replace("&", "")
    text = text.replace("f64::NAN", "nan")
    text = text.replace("f64::NEG_INFINITY", "-inf").replace("f64::INFINITY", "inf")
    text = re.sub(r"\btrue\b", "True", text)
    text = re.sub(r"\bfalse\b", "False", text)
    return eval(text, {"__builtins__": {}}, {"nan": math.nan, "inf": math.inf})  # noqa: S307


def load(name: str) -> dict:
    """Parse every top-level constant of the vendored upstream file ``name``.

    Only lines that start a ``const`` item are read; statements are matched
    up to their terminating ``;`` (array bodies may span lines).
    """
    src = path(name).read_text()
    # Drop line comments, attributes and `#![...]` inner attributes.
    lines = [
        ln
        for ln in src.splitlines()
        if not ln.lstrip().startswith(("//", "#[", "#!["))
    ]
    text = "\n".join(lines)
    out = {}
    pos = 0
    head = re.compile(r"^\s*(?:pub\s+)?const\s+([A-Z0-9_]+)\s*:", re.MULTILINE)
    while True:
        m = head.search(text, pos)
        if not m:
            break
        end = text.index(";", m.end())
        stmt = text[m.start() : end + 1]
        cm = _CONST.match(stmt)
        if cm is None:  # e.g. a `;` inside the type (`[f64; N]`): extend
            end = text.index(";", end + 1)
            stmt = text[m.start() : end + 1]
            cm = _CONST.match(stmt)
        assert cm is not None, stmt[:80]
        out[cm.group(1)] = _to_python(cm.group(3))
        pos = end + 1
    return out
