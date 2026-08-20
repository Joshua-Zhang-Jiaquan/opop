from __future__ import annotations

import pytest

from opop.gpu.contracts import (
    ContractDecodeError,
    MigrationRejectedError,
    NonFiniteNumberError,
    SemanticRegion,
    SchemaMismatchError,
    UnknownFieldError,
    UnsupportedVersionError,
    decode_contract,
    encode_contract,
    reject_migration,
)


VALID_LINEAGE = '{"schema":"opop.gpu.contract","version":1,"kind":"lineage_manifest","payload":{"candidate_id":"candidate.vector","parent_ids":[],"transformations":["seed"],"seed":17,"generation":0}}'


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_decoder_rejects_nonfinite_json_constants(constant: str) -> None:
    # Given malformed JSON evidence containing a nonfinite extension token.
    document = VALID_LINEAGE.replace("17", constant, 1)

    # When the external bytes cross the decoder.
    # Then no sanitization or partial object is returned.
    with pytest.raises(NonFiniteNumberError):
        decode_contract(document)


def test_decoder_rejects_unknown_envelope_field() -> None:
    # Given a schema envelope with an unrecognized field.
    document = VALID_LINEAGE[:-1] + ',"legacy":true}'

    # When decoding is attempted.
    # Then the exact envelope gate reports the unknown field.
    with pytest.raises(UnknownFieldError, match="legacy"):
        decode_contract(document)


def test_decoder_rejects_unknown_nested_field() -> None:
    # Given a payload that attempts to smuggle an unversioned field.
    document = VALID_LINEAGE.replace('"generation":0', '"generation":0,"controller_state":{}')

    # When decoding is attempted.
    # Then nested unknown fields fail closed.
    with pytest.raises(UnknownFieldError, match="controller_state"):
        decode_contract(document)


def test_decoder_rejects_boolean_symbolic_dimension_bound(sdpa_region: SemanticRegion) -> None:
    # Given a symbolic dimension with a boolean smuggled into an integer field.
    document = encode_contract(sdpa_region).replace(b'"maximum":8', b'"maximum":true', 1)

    # When the external bytes cross the decoder.
    # Then booleans cannot inherit Python's integer semantics.
    with pytest.raises(ContractDecodeError, match="integer or null"):
        decode_contract(document)


def test_decoder_rejects_unsupported_schema_name() -> None:
    # Given an artifact from a foreign or legacy schema family.
    document = VALID_LINEAGE.replace("opop.gpu.contract", "opop.coip.contract")

    # When decoding is attempted.
    # Then schema confusion is represented by a package-local typed error.
    with pytest.raises(SchemaMismatchError):
        decode_contract(document)


@pytest.mark.parametrize("version", [0, 2, 999])
def test_decoder_rejects_unsupported_schema_version(version: int) -> None:
    # Given a contract envelope outside the only supported version.
    document = VALID_LINEAGE.replace('"version":1', f'"version":{version}')

    # When decoding is attempted.
    # Then no implicit migration or partial decode occurs.
    with pytest.raises(UnsupportedVersionError):
        decode_contract(document)


def test_migration_attempt_is_deterministically_rejected() -> None:
    # Given bytes from an old schema and a request to reach the current version.
    old_document = VALID_LINEAGE.replace('"version":1', '"version":0')

    # When migration is requested repeatedly.
    # Then the package exposes no fallback path and reports the same typed refusal.
    with pytest.raises(MigrationRejectedError) as first:
        reject_migration(old_document, target_version=1)
    with pytest.raises(MigrationRejectedError) as second:
        reject_migration(old_document, target_version=1)
    assert first.value == second.value


@pytest.mark.parametrize("document", ["", "null", "[]", "{}", "not-json"])
def test_decoder_rejects_malformed_or_partial_input(document: str) -> None:
    # Given malformed syntax or a partial non-envelope value.
    # When decoding is attempted.
    # Then no misleading success object escapes.
    with pytest.raises(ContractDecodeError):
        decode_contract(document)
