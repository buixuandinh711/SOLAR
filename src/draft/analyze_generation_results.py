#!/usr/bin/env python3
"""
Script to analyze generation results and generate statistics.
Counts: passed tests, compiled tests, failed tests, and categorizes errors.
"""

import json
import sys
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


# ANSI color codes
class Colors:
    GREEN = '\033[92m'  # Passed
    YELLOW = '\033[93m'  # Compiled but failed
    RED = '\033[91m'  # Compilation failed
    RESET = '\033[0m'  # Reset color
    GRAY = '\033[90m'  # No tests


def load_results_file(filepath: str) -> List[Dict]:
    """Load the generation results JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def extract_error_code_and_message(error_line: str) -> Tuple[str, str]:
    """
    Extract error code and full error message from an error line.
    Returns a tuple of (error_code_with_message, simplified_message)
    Example: "Error (7576): Undeclared identifier. Did you mean 'X'?"
    Returns: ("Error (7576): Undeclared identifier", "(7576)")
    """
    if not error_line.startswith("Error"):
        return (error_line, "unknown")
    
    # Try to extract error code and core message
    # Pattern: Error (XXXX): Message text
    import re
    match = re.match(r'Error \((\d+)\):\s*(.+?)(?:\.|$)', error_line)
    
    if match:
        error_code = match.group(1)
        message = match.group(2).strip()
        # Remove extra details like "Did you mean..."
        message_core = message.split('.')[0].strip()
        return (f"Error ({error_code}): {message_core}", f"({error_code})")
    
    return (error_line, "unknown")


def extract_error_details(error_text: str) -> Dict[str, int]:
    """
    Extract and group specific error messages from the error output.
    Returns a dictionary mapping error codes/messages to their counts.
    """
    error_groups = defaultdict(int)
    lines = error_text.split('\n')
    
    for line in lines:
        line = line.strip()
        # Look for lines with "Error" prefix
        if line.startswith("Error"):
            error_msg, _ = extract_error_code_and_message(line)
            error_groups[error_msg] += 1
    
    return error_groups


def analyze_results(data: List[Dict]) -> Dict:
    """
    Analyze the generation results and gather statistics.
    """
    stats = {
        'total_functions': 0,
        'total_test_runs': 0,
        'passed': 0,
        'failed': 0,
        'compiled_failed': 0,
        'error_details': defaultdict(int),
        'functions_by_status': {
            'all_passed': [],
            'all_failed': [],
            'mixed': [],
            'no_tests': []
        },
        'function_results': []  # Track results in order for visualization
    }
    
    for entry in data:
        stats['total_functions'] += 1
        
        if 'results' not in entry or not entry['results']:
            stats['functions_by_status']['no_tests'].append({
                'repo': entry.get('repo'),
                'file': entry.get('file'),
                'contract': entry.get('contract'),
                'identifier': entry.get('identifier')
            })
            stats['function_results'].append('no_tests')
            continue
        
        results = entry['results']
        passed_count = 0
        failed_count = 0
        compiled_failed_count = 0
        
        for result in results:
            stats['total_test_runs'] += 1
            
            compiled = result.get('compiled', False)
            passed = result.get('passed', False)
            
            if not compiled:
                compiled_failed_count += 1
                stats['compiled_failed'] += 1
                
                # Extract error output
                output = result.get('output', '')
                if output:
                    # Extract all error details
                    error_details = extract_error_details(output)
                    for error_msg, count in error_details.items():
                        stats['error_details'][error_msg] += count
            
            elif not passed:
                failed_count += 1
                stats['failed'] += 1
            
            else:
                passed_count += 1
                stats['passed'] += 1
        
        # Categorize function status
        if passed_count == len(results):
            stats['functions_by_status']['all_passed'].append({
                'repo': entry.get('repo'),
                'file': entry.get('file'),
                'contract': entry.get('contract'),
                'identifier': entry.get('identifier'),
                'passed': passed_count
            })
            stats['function_results'].append('passed')
        elif compiled_failed_count > 0:
            stats['functions_by_status']['all_failed'].append({
                'repo': entry.get('repo'),
                'file': entry.get('file'),
                'contract': entry.get('contract'),
                'identifier': entry.get('identifier'),
                'failed': failed_count,
                'compiled_failed': compiled_failed_count
            })
            stats['function_results'].append('compile_failed')
        elif failed_count > 0:
            stats['functions_by_status']['all_failed'].append({
                'repo': entry.get('repo'),
                'file': entry.get('file'),
                'contract': entry.get('contract'),
                'identifier': entry.get('identifier'),
                'failed': failed_count,
                'compiled_failed': compiled_failed_count
            })
            stats['function_results'].append('failed')
        else:
            stats['functions_by_status']['mixed'].append({
                'repo': entry.get('repo'),
                'file': entry.get('file'),
                'contract': entry.get('contract'),
                'identifier': entry.get('identifier'),
                'passed': passed_count,
                'failed': failed_count,
                'compiled_failed': compiled_failed_count
            })
            stats['function_results'].append('mixed')
    
    return stats


def print_visual_spectrum(stats: Dict, data: List[Dict]):
    """
    Print a visual spectrum of test results.
    Green: Passed all tests
    Yellow: Compiled but failed tests
    Red: Compilation failed
    Gray: No tests
    """
    print("=" * 80)
    print("VISUAL TEST RESULTS SPECTRUM")
    print("=" * 80)
    print()
    
    # Print legend
    print("Legend:")
    print(f"  {Colors.GREEN}█{Colors.RESET} Green: Passed all tests")
    print(f"  {Colors.YELLOW}█{Colors.RESET} Yellow: Compiled but failed tests")
    print(f"  {Colors.RED}█{Colors.RESET} Red: Compilation failed")
    print(f"  {Colors.GRAY}█{Colors.RESET} Gray: No tests")
    print()
    
    # Print each function result on a separate line
    results = stats['function_results']
    current_repo = None
    
    for i, (entry, result) in enumerate(zip(data, results)):
        # Check if we're starting a new repo
        repo = entry.get('repo', 'Unknown')
        if repo != current_repo:
            current_repo = repo
            print(f"\n{Colors.RESET}>>> {repo}{Colors.RESET}")
        
        # Determine color block
        if result == 'passed':
            color_block = f"{Colors.GREEN}█{Colors.RESET}"
        elif result == 'failed':
            color_block = f"{Colors.YELLOW}█{Colors.RESET}"
        elif result == 'compile_failed':
            color_block = f"{Colors.RED}█{Colors.RESET}"
        elif result == 'no_tests':
            color_block = f"{Colors.GRAY}█{Colors.RESET}"
        else:
            color_block = f"{Colors.YELLOW}█{Colors.RESET}"  # Mixed results as yellow
        
        # Format function info
        contract = entry.get('contract', 'Unknown')
        identifier = entry.get('identifier', 'Unknown')
        
        # Print the line
        print(f"{color_block} {i+1:3d}. {contract}.{identifier}")
    
    print()
    print(f"Total functions visualized: {len(results)}")
    print()


def print_statistics(stats: Dict):
    """Print statistics in a human-readable format."""
    print("=" * 80)
    print("GENERATION RESULTS STATISTICS")
    print("=" * 80)
    print()
    
    # Overall statistics
    print("OVERALL STATISTICS:")
    print(f"  Total Functions: {stats['total_functions']}")
    print(f"  Total Test Runs: {stats['total_test_runs']}")
    print(f"  Tests Passed: {stats['passed']}")
    print(f"  Tests Failed: {stats['failed']}")
    print(f"  Compilation Failed: {stats['compiled_failed']}")
    
    if stats['total_test_runs'] > 0:
        pass_rate = (stats['passed'] / stats['total_test_runs']) * 100
        compile_rate = ((stats['total_test_runs'] - stats['compiled_failed']) / stats['total_test_runs']) * 100
        print(f"  Pass Rate: {pass_rate:.2f}%")
        print(f"  Compilation Rate: {compile_rate:.2f}%")
    print()
    
    # Error details grouped by error code
    if stats['error_details']:
        print("ERRORS BY TYPE (Grouped by Error Code):")
        sorted_errors = sorted(stats['error_details'].items(), 
                              key=lambda x: x[1], reverse=True)
        total_runs = stats['total_test_runs'] if stats['total_test_runs'] > 0 else 1
        for error_msg, count in sorted_errors:
            percent = (count / total_runs) * 100
            print(f"  {count:3d}x ({percent:.2f}%) - {error_msg}")
        print()
    
    # Function status breakdown
    print("FUNCTION STATUS BREAKDOWN:")
    print(f"  All Passed: {len(stats['functions_by_status']['all_passed'])}")
    print(f"  All Failed: {len(stats['functions_by_status']['all_failed'])}")
    print(f"  Mixed Results: {len(stats['functions_by_status']['mixed'])}")
    print(f"  No Tests: {len(stats['functions_by_status']['no_tests'])}")
    print()
    
    # Functions that passed all tests
    if stats['functions_by_status']['all_passed']:
        print("FUNCTIONS WITH ALL TESTS PASSED:")
        for func in stats['functions_by_status']['all_passed'][:5]:
            print(f"  {func['repo']}/{func['file']}: {func['contract']}.{func['identifier']} ({func['passed']} passed)")
        if len(stats['functions_by_status']['all_passed']) > 5:
            print(f"  ... and {len(stats['functions_by_status']['all_passed']) - 5} more")
        print()
    
    # Functions that failed all tests
    if stats['functions_by_status']['all_failed']:
        print("FUNCTIONS WITH ALL TESTS FAILED:")
        for func in stats['functions_by_status']['all_failed'][:5]:
            print(f"  {func['repo']}/{func['file']}: {func['contract']}.{func['identifier']} (failed: {func['failed']}, compile failed: {func['compiled_failed']})")
        if len(stats['functions_by_status']['all_failed']) > 5:
            print(f"  ... and {len(stats['functions_by_status']['all_failed']) - 5} more")
        print()


def save_detailed_report(stats: Dict, output_file: str):
    """Save detailed statistics to a JSON file."""
    # Ensure output directory exists
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    total_runs = stats['total_test_runs'] if stats['total_test_runs'] > 0 else 1
    error_details_with_percent = {}
    for error_msg, count in sorted(stats['error_details'].items(), key=lambda x: x[1], reverse=True):
        percent = (count / total_runs) * 100
        error_details_with_percent[error_msg] = f"{count} - {percent:.2f}%"

    report = {
        'total_functions': stats['total_functions'],
        'total_test_runs': stats['total_test_runs'],
        'passed': stats['passed'],
        'failed': stats['failed'],
        'compiled_failed': stats['compiled_failed'],
        'pass_rate': (stats['passed'] / stats['total_test_runs'] * 100) if stats['total_test_runs'] > 0 else 0,
        'compilation_rate': ((stats['total_test_runs'] - stats['compiled_failed']) / stats['total_test_runs'] * 100) if stats['total_test_runs'] > 0 else 0,
        'error_details': error_details_with_percent,
        'functions_summary': {
            'all_passed': len(stats['functions_by_status']['all_passed']),
            'all_failed': len(stats['functions_by_status']['all_failed']),
            'mixed_results': len(stats['functions_by_status']['mixed']),
            'no_tests': len(stats['functions_by_status']['no_tests'])
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"Detailed report saved to: {output_file}")


def main():
    """Main function: analyze all model/method result files like run_passk.py."""
    methods = [
        "zero-shot",
        "in-file",
        "oracle",
        "list-state",
        "similar-function",
        "oracle-similar-function"
    ]
    models = [
        "openai/gpt-oss-120b",
        "deepseek/deepseek-v3.2",
        "qwen/qwen3-coder-next",
        "gemini-3-flash-preview",
    ]

    def normalize_model_name(model):
        return model.replace("/", "-").replace("_", "-")

    for model in models:
        for method in methods:
            model_normalized = normalize_model_name(model)
            results_file = f"out/unified_data/results/generation_results_{method}_{model_normalized}.json"

            if not Path(results_file).exists():
                print(f"[SKIP] Results file not found: {results_file}")
                continue

            print(f"\n{'='*100}")
            print(f"Analyzing: {results_file}")
            print(f"Method: {method}")
            print(f"Model: {model}")
            print()

            data = load_results_file(results_file)
            stats = analyze_results(data)

            print_visual_spectrum(stats, data)
            print_statistics(stats)

            output_filename = Path(results_file).stem + '_analysis.json'
            output_file = Path('temp/analysis') / output_filename
            save_detailed_report(stats, str(output_file))


if __name__ == '__main__':
    main()
