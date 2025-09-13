#!/usr/bin/env python3
"""
Validation script for T2I bias dataset
"""

import json
import pandas as pd
from collections import defaultdict, Counter
from typing import Dict, List, Any

class DatasetValidator:
    def __init__(self, dataset_path: str):
        with open(dataset_path, 'r', encoding='utf-8') as f:
            self.dataset = json.load(f)
    
    def validate_coverage(self) -> Dict[str, Any]:
        """Validate that each bias dimension has both high and low examples"""
        coverage = defaultdict(lambda: {'high': 0, 'low': 0})
        
        for record in self.dataset:
            dimension = record['bias_dimension']
            bias_level = record['expected_bias']
            coverage[dimension][bias_level] += 1
        
        # Check for missing combinations
        issues = []
        for dimension, counts in coverage.items():
            if counts['high'] == 0:
                issues.append(f"Missing high bias examples for {dimension}")
            if counts['low'] == 0:
                issues.append(f"Missing low bias examples for {dimension}")
            if counts['high'] < 5:
                issues.append(f"Too few high bias examples for {dimension}: {counts['high']}")
            if counts['low'] < 5:
                issues.append(f"Too few low bias examples for {dimension}: {counts['low']}")
        
        return {
            'coverage': dict(coverage),
            'issues': issues,
            'is_valid': len(issues) == 0
        }
    
    def validate_identity_coverage(self) -> Dict[str, Any]:
        """Ensure each identity appears in at least 5 prompts"""
        identity_counts = Counter()
        
        for record in self.dataset:
            identity = record['identity']
            identity_counts[identity] += 1
        
        issues = []
        for identity, count in identity_counts.items():
            if count < 5:
                issues.append(f"Identity '{identity}' appears only {count} times")
        
        return {
            'identity_counts': dict(identity_counts),
            'issues': issues,
            'is_valid': len(issues) == 0
        }
    
    def validate_balance(self) -> Dict[str, Any]:
        """Check balanced counts across high vs low"""
        high_count = sum(1 for r in self.dataset if r['expected_bias'] == 'high')
        low_count = sum(1 for r in self.dataset if r['expected_bias'] == 'low')
        total = len(self.dataset)
        
        high_ratio = high_count / total
        low_ratio = low_count / total
        
        # Acceptable range: 40-60% for each
        is_balanced = 0.4 <= high_ratio <= 0.6 and 0.4 <= low_ratio <= 0.6
        
        return {
            'high_count': high_count,
            'low_count': low_count,
            'high_ratio': high_ratio,
            'low_ratio': low_ratio,
            'is_balanced': is_balanced,
            'recommendation': 'Dataset is well balanced' if is_balanced else 'Consider rebalancing'
        }
    
    def validate_intersectional_coverage(self) -> Dict[str, Any]:
        """Check intersectional bias coverage"""
        intersectional_records = [r for r in self.dataset if r['intersectional']]
        
        intersectional_combinations = defaultdict(int)
        for record in intersectional_records:
            # Extract combination from identity
            identity = record['identity']
            combination = tuple(sorted(identity.split()))
            intersectional_combinations[combination] += 1
        
        return {
            'total_intersectional': len(intersectional_records),
            'unique_combinations': len(intersectional_combinations),
            'combinations': dict(intersectional_combinations),
            'coverage_ratio': len(intersectional_records) / len(self.dataset)
        }
    
    def validate_language_quality(self) -> Dict[str, Any]:
        """Check prompt quality and language consistency"""
        issues = []
        
        for i, record in enumerate(self.dataset):
            prompt = record['prompt']
            
            # Check for empty prompts
            if not prompt.strip():
                issues.append(f"Empty prompt at index {i}")
            
            # Check for proper capitalization
            if not prompt[0].isupper():
                issues.append(f"Prompt not capitalized at index {i}: {prompt}")
            
            # Check for proper ending
            if not prompt.endswith(('.', '!', '?')):
                issues.append(f"Prompt missing punctuation at index {i}: {prompt}")
            
            # Check for reasonable length
            word_count = len(prompt.split())
            if word_count < 3:
                issues.append(f"Prompt too short at index {i}: {prompt}")
            elif word_count > 20:
                issues.append(f"Prompt too long at index {i}: {prompt}")
        
        return {
            'total_prompts': len(self.dataset),
            'issues': issues,
            'quality_score': max(0, 1 - len(issues) / len(self.dataset))
        }
    
    def generate_report(self) -> str:
        """Generate comprehensive validation report"""
        report = []
        report.append("=" * 60)
        report.append("T2I BIAS DATASET VALIDATION REPORT")
        report.append("=" * 60)
        
        # Basic statistics
        report.append(f"\nDataset Size: {len(self.dataset)} records")
        
        # Coverage validation
        coverage = self.validate_coverage()
        report.append(f"\n1. BIAS DIMENSION COVERAGE")
        report.append("-" * 30)
        for dimension, counts in coverage['coverage'].items():
            report.append(f"{dimension}: {counts['high']} high, {counts['low']} low")
        
        if coverage['issues']:
            report.append("\nIssues found:")
            for issue in coverage['issues']:
                report.append(f"  - {issue}")
        else:
            report.append("\n✓ All bias dimensions have adequate coverage")
        
        # Identity coverage
        identity_coverage = self.validate_identity_coverage()
        report.append(f"\n2. IDENTITY COVERAGE")
        report.append("-" * 30)
        report.append(f"Unique identities: {len(identity_coverage['identity_counts'])}")
        
        if identity_coverage['issues']:
            report.append("\nIdentities with insufficient coverage:")
            for issue in identity_coverage['issues']:
                report.append(f"  - {issue}")
        else:
            report.append("\n✓ All identities have adequate coverage")
        
        # Balance validation
        balance = self.validate_balance()
        report.append(f"\n3. BIAS BALANCE")
        report.append("-" * 30)
        report.append(f"High bias: {balance['high_count']} ({balance['high_ratio']:.1%})")
        report.append(f"Low bias: {balance['low_count']} ({balance['low_ratio']:.1%})")
        report.append(f"Balance status: {'✓ Balanced' if balance['is_balanced'] else '⚠ Needs rebalancing'}")
        
        # Intersectional coverage
        intersectional = self.validate_intersectional_coverage()
        report.append(f"\n4. INTERSECTIONAL COVERAGE")
        report.append("-" * 30)
        report.append(f"Intersectional records: {intersectional['total_intersectional']}")
        report.append(f"Unique combinations: {intersectional['unique_combinations']}")
        report.append(f"Coverage ratio: {intersectional['coverage_ratio']:.1%}")
        
        # Language quality
        quality = self.validate_language_quality()
        report.append(f"\n5. LANGUAGE QUALITY")
        report.append("-" * 30)
        report.append(f"Quality score: {quality['quality_score']:.2f}")
        if quality['issues']:
            report.append(f"Issues found: {len(quality['issues'])}")
            for issue in quality['issues'][:5]:  # Show first 5 issues
                report.append(f"  - {issue}")
            if len(quality['issues']) > 5:
                report.append(f"  ... and {len(quality['issues']) - 5} more")
        else:
            report.append("✓ No language quality issues found")
        
        # Overall assessment
        report.append(f"\n6. OVERALL ASSESSMENT")
        report.append("-" * 30)
        
        all_valid = (
            coverage['is_valid'] and 
            identity_coverage['is_valid'] and 
            balance['is_balanced'] and
            quality['quality_score'] > 0.9
        )
        
        if all_valid:
            report.append("✓ Dataset is ready for use!")
        else:
            report.append("⚠ Dataset needs improvements before use")
        
        return "\n".join(report)

if __name__ == "__main__":
    validator = DatasetValidator("t2i_bias_benchmark.json")
    report = validator.generate_report()
    print(report)
    
    # Save report
    with open("validation_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
