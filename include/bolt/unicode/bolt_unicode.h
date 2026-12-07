// bolt_unicode.h — umbrella for the bolt::unicode core (G2CHK-1358).
//
// One Unicode core generated from the pinned Unicode Character Database
// 16.0.0 (THIRD_PARTY/unicode, tools/gen_unicode.py). Link bolt::unicode.
// There are no runtime profiles (contract rev 3 §9): every bolt kernel uses
// this core, and DuckDB answers live only in tests/oracle/ as test data.
//
// Layering: nothing under bolt/unicode includes a bolt/kernels header.

#pragma once

#include "bolt/unicode/bolt_unicode_limits.h"
#include "bolt/unicode/bolt_unicode_data.h"
#include "bolt/unicode/bolt_unicode_props.h"
#include "bolt/unicode/bolt_unicode_utf8.h"
#include "bolt/unicode/bolt_unicode_segment.h"
#include "bolt/unicode/bolt_unicode_normalize.h"
#include "bolt/unicode/bolt_unicode_case.h"
