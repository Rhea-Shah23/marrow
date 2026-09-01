#!/bin/sh
# Dumps the hardware facts that every performance target in docs/SPEC.md depends on.
# Run this first on any new machine, and paste the output into the report so the
# numbers there can be traced back to something.

set -eu

probe() {
    # sysctl exits nonzero for keys the chip doesn't expose, which is itself
    # information -- an absent feature flag means the instruction isn't there.
    printf '%-24s %s\n' "$1" "$(sysctl -n "$2" 2>/dev/null || echo '(absent)')"
}

echo "cpu"
probe "brand"             machdep.cpu.brand_string
probe "performance cores" hw.perflevel0.physicalcpu
probe "efficiency cores"  hw.perflevel1.physicalcpu
probe "physical cores"    hw.physicalcpu

echo
echo "memory"
probe "bytes"             hw.memsize
probe "page size"         hw.pagesize
probe "l1d (perf)"        hw.perflevel0.l1dcachesize
probe "l2 (perf)"         hw.perflevel0.l2cachesize
probe "cache line"        hw.cachelinesize

echo
echo "isa"
# DotProd gates SDOT, which the whole decode kernel is built on. I8MM gates
# SMMLA. SME only exists on M4 and later.
probe "FEAT_DotProd"      hw.optional.arm.FEAT_DotProd
probe "FEAT_I8MM"         hw.optional.arm.FEAT_I8MM
probe "FEAT_BF16"         hw.optional.arm.FEAT_BF16
probe "FEAT_SME"          hw.optional.arm.FEAT_SME

echo
echo "toolchain"
printf '%-24s %s\n' "macos"   "$(sw_vers -productVersion)"
printf '%-24s %s\n' "clang"   "$(clang --version | head -1)"
printf '%-24s %s\n' "llvm-mc" "$(xcrun -f llvm-mc 2>/dev/null || echo '(absent)')"
printf '%-24s %s\n' "objdump" "$(xcrun -f llvm-objdump 2>/dev/null || echo '(absent)')"

echo
echo "power"
# Throttling invalidates a benchmark run, so record this alongside every number.
pmset -g batt | head -1
