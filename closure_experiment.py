"""
Closure Experiment for Prime Number Theory

This module implements closure-based approaches to understanding prime structure:
1. Multiplicative closure: numbers derivable as products of earlier primes
2. Sum+product closure: numbers derivable as sums OR products of earlier escapes

The goal is to test if "escapes" from these closures reveal novel patterns.
"""

from typing import Set, List, Tuple
import math


def is_prime(n: int) -> bool:
    """Standard primality test."""
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for i in range(3, int(math.sqrt(n)) + 1, 2):
        if n % i == 0:
            return False
    return True


def get_primes_up_to(limit: int) -> List[int]:
    """Generate all primes up to limit."""
    return [n for n in range(2, limit + 1) if is_prime(n)]


class MultiplicativeClosure:
    """
    Implements the multiplicative closure approach:
    - Start with seeds {2, 3}
    - Derived = all products of earlier primes (including powers)
    - Escapes = numbers not derivable from earlier escapes
    """

    def __init__(self, initial_seeds: List[int] = None):
        self.seeds = initial_seeds or [2, 3]
        self.escapes = []
        self.closure = set()

    def compute_closure(self, primes: List[int]) -> Set[int]:
        """Compute multiplicative closure of a set of primes up to max."""
        if not primes:
            return set()

        max_val = max(primes) ** 2  # reasonable upper bound
        closure = set()

        # Generate all products and powers
        to_process = list(primes)
        closure.update(primes)

        # Iteratively generate products
        for p in primes:
            power = p
            while power <= max_val:
                closure.add(power)
                # Multiply by all primes to generate composite products
                for q in primes:
                    prod = power * q
                    if prod <= max_val:
                        closure.add(prod)
                power *= p

        return closure

    def find_escapes(self, limit: int) -> Tuple[List[int], Set[int]]:
        """
        Find all escapes up to limit using greedy algorithm.
        Returns: (escapes, final_closure)

        Key: For each n, check if it's in the closure of escapes STRICTLY LESS than n.
        """
        escapes = list(self.seeds)

        for n in range(max(self.seeds) + 1, limit + 1):
            # Compute closure of escapes strictly less than n
            earlier_escapes = [e for e in escapes if e < n]
            closure = self.compute_closure(earlier_escapes)

            # If n is not in the closure, it's an escape
            if n not in closure:
                escapes.append(n)

        final_closure = self.compute_closure(escapes)
        return escapes, final_closure

    def verify_prime_match(self, limit: int) -> bool:
        """Check if escapes exactly match primes."""
        escapes, _ = self.find_escapes(limit)
        primes = get_primes_up_to(limit)
        return escapes == primes


class SumProductClosure:
    """
    Implements sum+product closure:
    - Start with seeds {2, 3}
    - Derived = all sums OR products of earlier escapes
    - This is a tighter constraint than multiplication alone
    """

    def __init__(self, initial_seeds: List[int] = None, fixed_seeds: bool = False):
        self.seeds = initial_seeds or [2, 3]
        self.fixed_seeds = fixed_seeds  # If True, closure only from initial seeds

    def compute_closure(self, escapes: List[int], max_val: int, iterative: bool = True) -> Set[int]:
        """
        Compute sum+product closure of escapes up to max_val.

        Args:
            escapes: The seed set
            max_val: Maximum value to compute up to
            iterative: If True, iteratively expand closure. If False, only pairwise operations.
        """
        closure = set(escapes)

        if not iterative:
            # Non-iterative: only direct pairwise sums and products of escapes
            for i, a in enumerate(escapes):
                for b in escapes[i:]:
                    s = a + b
                    if s <= max_val:
                        closure.add(s)
                    p = a * b
                    if p <= max_val:
                        closure.add(p)
            return closure

        # Iterative expansion
        # Add all pairwise sums and products first
        for i, a in enumerate(escapes):
            for b in escapes[i:]:
                s = a + b
                if s <= max_val:
                    closure.add(s)
                p = a * b
                if p <= max_val:
                    closure.add(p)

        # Iteratively expand with products and sums until no new elements
        prev_size = 0
        max_iterations = 100  # Safety limit
        iteration = 0

        while len(closure) > prev_size and iteration < max_iterations:
            prev_size = len(closure)
            new_elements = set()

            for a in escapes:
                for c in list(closure):
                    # Sum
                    s = a + c
                    if s <= max_val and s not in closure:
                        new_elements.add(s)
                    # Product
                    p = a * c
                    if p <= max_val and p not in closure:
                        new_elements.add(p)

            closure.update(new_elements)
            iteration += 1

        return closure

    def find_escapes(self, limit: int, iterative: bool = False) -> Tuple[List[int], Set[int]]:
        """
        Find all sum+product escapes up to limit.

        Args:
            limit: Maximum value to search
            iterative: If True, use iterative closure expansion. If False, only pairwise.

        Returns: (escapes, final_closure)
        """
        if self.fixed_seeds:
            # Closure computed ONLY from initial seeds, never updated
            closure = self.compute_closure(self.seeds, limit, iterative=iterative)
            escapes = [n for n in range(2, limit + 1) if n not in closure]
            return escapes, closure

        # Standard: closure from growing set of escapes
        escapes = list(self.seeds)

        for n in range(max(self.seeds) + 1, limit + 1):
            # Compute closure of earlier escapes only
            earlier_escapes = [e for e in escapes if e < n]
            closure = self.compute_closure(earlier_escapes, n, iterative=iterative)

            if n not in closure:
                escapes.append(n)

        final_closure = self.compute_closure(escapes, limit, iterative=iterative)
        return escapes, final_closure

    def analyze_escapes(self, limit: int, iterative: bool = False) -> dict:
        """
        Comprehensive analysis of sum+product escapes.

        Args:
            limit: Maximum value to search
            iterative: If True, use iterative closure. If False, only pairwise.

        Returns: {
            'escapes': list of escapes,
            'gaps': list of gaps between consecutive escapes,
            'prime_escapes': escapes that are prime,
            'composite_escapes': escapes that are composite,
            'closure_density': closure size / limit
        }
        """
        escapes, closure = self.find_escapes(limit, iterative=iterative)

        # Compute gaps
        gaps = [escapes[i+1] - escapes[i] for i in range(len(escapes) - 1)]

        # Classify escapes
        primes = set(get_primes_up_to(limit))
        prime_escapes = [e for e in escapes if e in primes]
        composite_escapes = [e for e in escapes if e not in primes]

        # Closure density
        density = len(closure) / limit if limit > 0 else 0

        return {
            'escapes': escapes,
            'gaps': gaps,
            'prime_escapes': prime_escapes,
            'composite_escapes': composite_escapes,
            'closure_density': density,
            'total_escapes': len(escapes),
            'closure_size': len(closure)
        }


def test_multiplicative_closure():
    """Test claim: multiplicative closure escapes = primes exactly."""
    print("=" * 70)
    print("TEST 1: Multiplicative Closure")
    print("=" * 70)

    mc = MultiplicativeClosure(initial_seeds=[2, 3])

    for limit in [20, 50, 100]:
        escapes, closure = mc.find_escapes(limit)
        primes = get_primes_up_to(limit)
        match = escapes == primes

        print(f"\nLimit: {limit}")
        print(f"Escapes: {escapes[:15]}..." if len(escapes) > 15 else f"Escapes: {escapes}")
        print(f"Primes:  {primes[:15]}..." if len(primes) > 15 else f"Primes:  {primes}")
        print(f"Match: {match}")

        if not match:
            # Show differences
            only_in_escapes = set(escapes) - set(primes)
            only_in_primes = set(primes) - set(escapes)
            if only_in_escapes:
                print(f"  Only in escapes: {sorted(only_in_escapes)}")
            if only_in_primes:
                print(f"  Only in primes: {sorted(only_in_primes)}")


def test_sum_product_closure():
    """Test sum+product closure for novel patterns."""
    print("\n" + "=" * 70)
    print("TEST 2: Sum+Product Closure (Non-Iterative - Pairwise Only)")
    print("=" * 70)

    spc = SumProductClosure(initial_seeds=[2, 3])

    for limit in [100, 500, 1000]:
        analysis = spc.analyze_escapes(limit, iterative=False)

        print(f"\nLimit: {limit}")
        print(f"Total escapes: {analysis['total_escapes']}")
        print(f"Escapes: {analysis['escapes'][:20]}")

        if len(analysis['escapes']) > 1:
            print(f"\nFirst 20 gaps: {analysis['gaps'][:20]}")

            # Check for 14/28 alternating pattern
            if len(analysis['gaps']) >= 10:
                first_10_gaps = analysis['gaps'][:10]
                pattern_match = all(
                    (g == 14 if i % 2 == 0 else g == 28)
                    for i, g in enumerate(first_10_gaps)
                )
                print(f"\n14/28 alternating pattern in first 10 gaps: {pattern_match}")
                if not pattern_match:
                    expected = [14, 28, 14, 28, 14, 28, 14, 28, 14, 28]
                    print(f"  Expected: {expected}")
                    print(f"  Actual:   {first_10_gaps}")

        # Composite escapes
        if analysis['composite_escapes']:
            print(f"\nComposite escapes: {analysis['composite_escapes'][:10]}")

            # Factor composite escapes
            print("Factorizations:")
            for comp in analysis['composite_escapes'][:10]:
                factors = []
                n = comp
                for p in range(2, int(math.sqrt(comp)) + 1):
                    while n % p == 0:
                        factors.append(p)
                        n //= p
                if n > 1:
                    factors.append(n)
                print(f"  {comp} = {' × '.join(map(str, factors))}")
        else:
            print("\nNo composite escapes found.")

        print(f"\nClosure density: {analysis['closure_density']:.4f}")


def test_fixed_seed_closure():
    """Test closure computed only from initial seeds {2,3}, never updated."""
    print("\n" + "=" * 70)
    print("TEST 3: Fixed-Seed Sum+Product Closure")
    print("(Closure computed ONLY from {2,3}, not from discovered escapes)")
    print("=" * 70)

    spc = SumProductClosure(initial_seeds=[2, 3], fixed_seeds=True)

    for limit in [100, 500, 1000]:
        analysis = spc.analyze_escapes(limit, iterative=True)

        print(f"\nLimit: {limit}")
        print(f"Total escapes: {analysis['total_escapes']}")
        print(f"First 20 escapes: {analysis['escapes'][:20]}")

        if len(analysis['gaps']) > 0:
            print(f"First 20 gaps: {analysis['gaps'][:20]}")

            # Check for 14/28 pattern
            if len(analysis['gaps']) >= 10:
                first_10_gaps = analysis['gaps'][:10]
                pattern_match = all(
                    (g == 14 if i % 2 == 0 else g == 28)
                    for i, g in enumerate(first_10_gaps)
                )
                print(f"\n14/28 alternating pattern in first 10 gaps: {pattern_match}")
                if not pattern_match:
                    expected = [14, 28, 14, 28, 14, 28, 14, 28, 14, 28]
                    print(f"  Expected: {expected}")
                    print(f"  Actual:   {first_10_gaps}")

        if analysis['composite_escapes']:
            print(f"\nFirst 10 composite escapes: {analysis['composite_escapes'][:10]}")


def analyze_gap_patterns():
    """Deep dive into gap patterns."""
    print("\n" + "=" * 70)
    print("TEST 4: Gap Pattern Analysis (Non-Iterative)")
    print("=" * 70)

    spc = SumProductClosure(initial_seeds=[2, 3])
    analysis = spc.analyze_escapes(2000, iterative=False)

    gaps = analysis['gaps']

    print(f"\nTotal escapes: {len(analysis['escapes'])}")
    print(f"All gaps: {gaps}")

    # Check how long the 14/28 pattern holds
    pattern_length = 0
    for i, g in enumerate(gaps):
        expected = 14 if i % 2 == 0 else 28
        if g == expected:
            pattern_length += 1
        else:
            break

    print(f"\n14/28 pattern holds for first {pattern_length} gaps")

    if pattern_length < len(gaps):
        print(f"Pattern breaks at gap {pattern_length + 1}: {gaps[pattern_length]}")
        print(f"Escapes around break: {analysis['escapes'][pattern_length-1:pattern_length+2]}")


if __name__ == "__main__":
    print("CLOSURE EXPERIMENT FOR PRIME NUMBER THEORY")
    print("Testing Windsurf's claims about multiplicative and sum+product closures\n")

    test_multiplicative_closure()
    test_sum_product_closure()
    test_fixed_seed_closure()
    analyze_gap_patterns()

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
