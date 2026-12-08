# Security Review Summary

## Scope

This review examined the student health insurance mock-data pipeline, with
particular attention to consent enforcement, linkage between analytical exports
and administrative records, and CSVs opened in spreadsheet software. The data
is described as synthetic; this review does not certify legal compliance or
replace a security assessment before using real student information.

## Findings

| # | Severity | Finding | Status |
|---|----------|---------|--------|
| 1 | MEDIUM | The consent gate could be bypassed when administrative consent data was missing or unavailable. | Fixed |
| 2 | MEDIUM | A stable `Policy_ID` in student pricing exports enabled linkage to administrative records. | Fixed |
| 3 | MEDIUM | Formula-like text in CSV exports could be interpreted as formulas by spreadsheet software. | Fixed |

### 1. Consent gate could be bypassed

**Risk:** Claims and pricing could be generated without confirming the
automated-scoring consent required by the pipeline, and guardian consent for
students under 18. Missing consent data must not silently permit processing.

**Remediation:** `src/underwriting.py` now raises an error if consent data is
not supplied or the administrative consent file cannot be found. The gate
requires DPA automated-scoring consent and, for minors, guardian consent.
Claims and pricing notebooks refuse to proceed when consent screening has not
been performed. The gate reads only the policy key and consent fields it needs.

### 2. Pricing export retained an administrative linkage key

**Risk:** Including `Policy_ID` in an analytical pricing export allowed rows to
be joined to administrative records, increasing the consequences of
unauthorized disclosure.

**Remediation:** `src/premium_engine.py` excludes `Policy_ID` from the
student-pricing export even if it is present in the configured column list.
`src/generators.py` no longer creates a direct `Student_Number` field in the
administrative dataset. The key remains in internal records where needed for
matching and consent enforcement.

### 3. CSV formula injection

**Risk:** Text values beginning with spreadsheet formula characters could be
evaluated when exported CSV files are opened in spreadsheet software.

**Remediation:** `src/csv_safety.py` prefixes formula-like text in string
columns before CSV output. The shared helper is used by the pricing export and
the data-generation and claims notebooks; numeric columns are not transformed.

## Verification

- `python -m unittest discover -s tests -v`: **12 tests passed**.
- The regression tests cover fail-closed consent handling, consent filtering,
  removal of direct student identifiers, spreadsheet-safe CSV output, and
  exclusion of the policy key from pricing exports.
- `git diff --check` completed successfully. Git emitted only line-ending
  normalization warnings for existing working-tree files.

## Limitations

The review is limited to the inspected repository pipeline and its current
synthetic dataset. It does not assess deployment access controls, notebook
hosting, external services, or the suitability of the consent language for a
real institution. Do not treat synthetic-data safeguards as sufficient
protection for real student health or identity data.
