#!/usr/bin/env python3
"""
Quick test script for Potentia using the small test dataset.
This script verifies that all Potentia modules work correctly.
"""

import scanpy as sc
import sys
import os

# Add the potentia package to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import potentia as pt


def test_potentia_pipeline():
    """Test the complete Potentia pipeline."""
    
    print("=== Potentia Quick Test ===")
    
    # Load the small test dataset
    print("1. Loading test data...")
    adata = sc.read_h5ad('examples/data_small.h5ad')
    print(f"   Dataset: {adata.n_obs} cells, {adata.n_vars} genes")
    
    # Test 1: Basic Potentia algorithm
    print("2. Running Potentia algorithm...")
    try:
        pt.tl.potentia(adata, n_slow_features=5, n_landmarks=500)
        print("   ✓ Potentia algorithm completed successfully")
        print(f"   Embedding shape: {adata.obsm['X_potentia'].shape}")
    except Exception as e:
        print(f"   ✗ Potentia algorithm failed: {e}")
        return False
    
    # Test 2: Pseudotime computation
    print("3. Computing pseudotime...")
    try:
        pt.tl.potentia_pseudotime(adata, method='spectral')
        print("   ✓ Pseudotime computation completed")
        pseudotime_key = 'potentia_pseudotime_spectral'
        print(f"   Pseudotime range: {adata.obs[pseudotime_key].min():.3f} to {adata.obs[pseudotime_key].max():.3f}")
    except Exception as e:
        print(f"   ✗ Pseudotime computation failed: {e}")
        return False
    
    # Test 3: Branching analysis
    print("4. Analyzing branching structure...")
    try:
        pt.tl.potentia_branching(adata, n_simulations=100)
        print("   ✓ Branching analysis completed")
        
        # Check results
        if 'potentia_branching' in adata.uns:
            attractors = adata.uns['potentia_branching']['attractors']
            n_attractors = len(attractors['attractor_indices'])
            print(f"   Found {n_attractors} attractors")
    except Exception as e:
        print(f"   ✗ Branching analysis failed: {e}")
        return False
    
    # Test 4: Marker gene identification
    print("5. Finding marker genes...")
    try:
        pt.tl.potentia_marker_genes(adata, top_n=10)
        print("   ✓ Marker gene identification completed")
        
        if 'potentia_marker_genes' in adata.uns:
            markers = adata.uns['potentia_marker_genes']['top_genes']
            print(f"   Top marker genes: {markers[:5]}")
    except Exception as e:
        print(f"   ✗ Marker gene identification failed: {e}")
        return False
    
    # Test 5: Result validation
    print("6. Validating results...")
    try:
        pt.tl.potentia_validate(adata)
        print("   ✓ Result validation completed")
        
        if 'potentia_validation' in adata.uns:
            print("   Validation metrics computed successfully")
    except Exception as e:
        print(f"   ✗ Result validation failed: {e}")
        return False
    
    # Test 6: Save results
    print("7. Saving results...")
    try:
        adata.write_h5ad('examples/test_results.h5ad', compression='gzip')
        print("   ✓ Results saved to examples/test_results.h5ad")
    except Exception as e:
        print(f"   ✗ Saving results failed: {e}")
        return False
    
    print("\n=== Test Summary ===")
    print("✓ All Potentia modules tested successfully!")
    print("✓ Test dataset: examples/data_small.h5ad")
    print("✓ Results saved: examples/test_results.h5ad")
    print("\nPotentia is ready for use! 🎉")
    
    return True


if __name__ == '__main__':
    # Test the main pipeline
    pipeline_success = test_potentia_pipeline()
    
    if pipeline_success:
        print("\n🎉 All tests passed! Potentia is working correctly.")
        print("\nNext steps:")
        print("1. Try with a larger dataset using the CLI: potentia stage1 data.h5ad --output stage1.h5ad")
        print("2. Run full pipeline: potentia stage1 data.h5ad && potentia stage2 ... && potentia stage3-proj-mds ...")
        print("3. Check the documentation: docs/quickstart.md")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
        sys.exit(1)