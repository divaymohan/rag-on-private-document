#!/usr/bin/env python3
"""
Test runner script for RAG pipeline tests
"""
import sys
import subprocess
import argparse
from pathlib import Path


def run_tests(test_type="all", verbose=False, coverage=False, parallel=False):
    """Run tests with specified options"""
    
    # Base pytest command
    cmd = ["python", "-m", "pytest"]
    
    # Add test path
    cmd.append("tests/")
    
    # Add verbosity
    if verbose:
        cmd.append("-vv")
    
    # Add coverage
    if coverage:
        cmd.extend(["--cov=app", "--cov-report=html", "--cov-report=term-missing"])
    
    # Add parallel execution
    if parallel:
        cmd.extend(["-n", "auto"])
    
    # Add test type filters
    if test_type == "unit":
        cmd.extend(["-m", "unit"])
    elif test_type == "integration":
        cmd.extend(["-m", "integration"])
    elif test_type == "api":
        cmd.extend(["-m", "api"])
    elif test_type == "service":
        cmd.extend(["-m", "service"])
    elif test_type == "model":
        cmd.extend(["-m", "model"])
    elif test_type == "database":
        cmd.extend(["-m", "database"])
    elif test_type == "vector":
        cmd.extend(["-m", "vector"])
    elif test_type == "middleware":
        cmd.extend(["-m", "middleware"])
    elif test_type == "dependencies":
        cmd.extend(["-m", "dependencies"])
    elif test_type == "fast":
        cmd.extend(["-m", "not slow"])
    elif test_type == "slow":
        cmd.extend(["-m", "slow"])
    
    # Add specific test files if requested
    if test_type in ["api", "service", "model", "database", "vector", "middleware", "dependencies"]:
        test_file_map = {
            "api": "test_api_routes.py",
            "service": ["test_rag_service.py", "test_ingestion_service.py", "test_storage_service.py", "test_chunking_service.py", "test_embedding_service.py"],
            "model": ["test_models.py", "test_database_models.py"],
            "database": "test_database_models.py",
            "vector": "test_vector_store.py",
            "middleware": "test_middleware.py",
            "dependencies": "test_dependencies.py"
        }
        
        if test_type in test_file_map:
            files = test_file_map[test_type]
            if isinstance(files, list):
                cmd.extend([f"tests/{f}" for f in files])
            else:
                cmd.append(f"tests/{files}")
    
    print(f"Running command: {' '.join(cmd)}")
    print("-" * 50)
    
    # Run the tests
    try:
        result = subprocess.run(cmd, check=False)
        return result.returncode
    except KeyboardInterrupt:
        print("\nTests interrupted by user")
        return 1
    except Exception as e:
        print(f"Error running tests: {e}")
        return 1


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Run RAG pipeline tests")
    parser.add_argument(
        "--type", 
        choices=[
            "all", "unit", "integration", "api", "service", "model", 
            "database", "vector", "middleware", "dependencies", "fast", "slow"
        ],
        default="all",
        help="Type of tests to run"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )
    parser.add_argument(
        "--coverage", "-c",
        action="store_true",
        help="Run with coverage report"
    )
    parser.add_argument(
        "--parallel", "-p",
        action="store_true",
        help="Run tests in parallel"
    )
    parser.add_argument(
        "--file", "-f",
        help="Run specific test file"
    )
    
    args = parser.parse_args()
    
    # Check if we're in the right directory
    if not Path("tests").exists():
        print("Error: tests directory not found. Please run from project root.")
        return 1
    
    # Run specific file if requested
    if args.file:
        cmd = ["python", "-m", "pytest", f"tests/{args.file}"]
        if args.verbose:
            cmd.append("-vv")
        if args.coverage:
            cmd.extend(["--cov=app", "--cov-report=html", "--cov-report=term-missing"])
        
        print(f"Running command: {' '.join(cmd)}")
        print("-" * 50)
        
        try:
            result = subprocess.run(cmd, check=False)
            return result.returncode
        except KeyboardInterrupt:
            print("\nTests interrupted by user")
            return 1
        except Exception as e:
            print(f"Error running tests: {e}")
            return 1
    
    # Run tests based on type
    return run_tests(
        test_type=args.type,
        verbose=args.verbose,
        coverage=args.coverage,
        parallel=args.parallel
    )


if __name__ == "__main__":
    sys.exit(main())


