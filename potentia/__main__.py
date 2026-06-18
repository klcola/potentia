#!/usr/bin/env python3
"""
Potentia command line interface entry point.

This module provides the main entry point for the potentia command line interface.

Usage:
    potentia stage1 input.h5ad --output output.h5ad --n-neighbors 30
    potentia stage2 input.h5ad --output output.h5ad --n-slow-features 10
    potentia stage3-spectral input.h5ad --output output.h5ad
    potentia stage3-proj-mds input.h5ad --output output.h5ad
    potentia stage3-proj-kernel input.h5ad --output output.h5ad
    potentia plugin embedding input.h5ad --color celltype --save plot.png
"""

import sys
import argparse
import scanpy as sc
import numpy as np
from pathlib import Path

from .plugins import get_available_plugins, load_plugin, validate_plugin


def main():
    """Main command line interface for potentia."""
    parser = argparse.ArgumentParser(
        description='Potentia: Infer cell state dynamics from single-cell data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run stage1 with preprocessing
  potentia stage1 input.h5ad --output stage1.h5ad --preprocess

  # Run individual stages
  potentia stage1 input.h5ad --output stage1.h5ad
  potentia stage2 input.h5ad --output stage2.h5ad

  # Run different embedding methods
  potentia stage3-spectral input.h5ad --output results.h5ad
  potentia stage3-proj-mds input.h5ad --output results.h5ad

  # Run a plugin
  potentia plugin embedding input.h5ad --color celltype --save plot.png

For plugin help:
  potentia plugin embedding --help
        """
    )

    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # =====================
    # stage1 command
    # =====================
    stage1_parser = subparsers.add_parser('stage1', help='Run Stage 1: Multi-scale topological graph construction')
    stage1_parser.add_argument('input', help='Input file (.h5ad)')
    stage1_parser.add_argument('--output', '-o', required=True,
                              help='Output file (.h5ad) with graph results')
    stage1_parser.add_argument('--preprocess', action='store_true',
                              help='Run standard scanpy preprocessing (QC, normalization, HVG, PCA)')
    stage1_parser.add_argument('--n-pcs', type=int, default=50,
                              help='Number of principal components (default: 50)')
    stage1_parser.add_argument('--n-top-genes', type=int, default=2000,
                              help='Number of highly variable genes (default: 2000)')
    stage1_parser.add_argument('--n-neighbors', type=int, default=30,
                              help='Number of neighbors (default: 30)')
    stage1_parser.add_argument('--no-gpu', action='store_true',
                              help='Disable GPU acceleration')
    stage1_parser.add_argument('--force', '-f', action='store_true',
                              help='Overwrite existing output files')

    # =====================
    # stage2 command
    # =====================
    stage2_parser = subparsers.add_parser('stage2', help='Run Stage 2: Spectral dynamics extraction')
    stage2_parser.add_argument('input', help='Input file (.h5ad) with graph results')
    stage2_parser.add_argument('--output', '-o', required=True,
                              help='Output file (.h5ad) with spectral results')
    stage2_parser.add_argument('--n-slow-features', type=int, default=10,
                              help='Number of slow features (default: 10)')
    stage2_parser.add_argument('--n-spectral-features', type=int, default=21,
                              help='Total spectral features (default: 21)')
    stage2_parser.add_argument('--force', '-f', action='store_true',
                              help='Overwrite existing output files')

    # =====================
    # stage3 commands
    # =====================
    stage3_spectral_parser = subparsers.add_parser('stage3-spectral',
                                                   help='Run Stage 3: Spectral potential distance embedding')
    stage3_spectral_parser.add_argument('input', help='Input file (.h5ad) with spectral results')
    stage3_spectral_parser.add_argument('--output', '-o', required=True,
                                       help='Output file (.h5ad) with embedding')
    stage3_spectral_parser.add_argument('--diffusion-time', type=int, default=10,
                                       help='Diffusion time (default: 10)')
    stage3_spectral_parser.add_argument('--n-landmarks', type=int, default=5000,
                                       help='Number of landmarks (default: 5000)')
    stage3_spectral_parser.add_argument('--force', '-f', action='store_true',
                                       help='Overwrite existing output files')

    stage3_proj_mds_parser = subparsers.add_parser('stage3-proj-mds',
                                                   help='Run Stage 3: Projective Landmark MDS embedding')
    stage3_proj_mds_parser.add_argument('input', help='Input file (.h5ad) with spectral results')
    stage3_proj_mds_parser.add_argument('--output', '-o', required=True,
                                       help='Output file (.h5ad) with embedding')
    stage3_proj_mds_parser.add_argument('--diffusion-time', type=int, default=10,
                                       help='Diffusion time (default: 10)')
    stage3_proj_mds_parser.add_argument('--n-landmarks', type=int, default=5000,
                                       help='Number of landmarks (default: 5000)')
    stage3_proj_mds_parser.add_argument('--force', '-f', action='store_true',
                                       help='Overwrite existing output files')

    stage3_proj_kernel_parser = subparsers.add_parser('stage3-proj-kernel',
                                                      help='Run Stage 3: Projective kernel spectral embedding')
    stage3_proj_kernel_parser.add_argument('input', help='Input file (.h5ad) with spectral results')
    stage3_proj_kernel_parser.add_argument('--output', '-o', required=True,
                                          help='Output file (.h5ad) with embedding')
    stage3_proj_kernel_parser.add_argument('--diffusion-time', type=int, default=10,
                                          help='Diffusion time (default: 10)')
    stage3_proj_kernel_parser.add_argument('--n-landmarks', type=int, default=5000,
                                          help='Number of landmarks (default: 5000)')
    stage3_proj_kernel_parser.add_argument('--kernel-mode', type=str, default='angular',
                                          choices=['angular', 'projective'],
                                          help='Kernel mode: angular (direction only) or projective (includes radial) (default: angular)')
    stage3_proj_kernel_parser.add_argument('--kernel-sigma', type=float, default=0.5,
                                          help='Kernel bandwidth parameter (default: 0.5)')
    stage3_proj_kernel_parser.add_argument('--radial-mode', type=str, default='log',
                                          choices=['log', 'raw', 'log_squared'],
                                          help='Radial coordinate mode: log, raw, or log_squared (default: log)')
    stage3_proj_kernel_parser.add_argument('--radial-scale', type=float, default=1.0,
                                          help='Radial coordinate scaling factor (default: 1.0)')
    stage3_proj_kernel_parser.add_argument('--force', '-f', action='store_true',
                                          help='Overwrite existing output files')

    # =====================
    # plugin command
    # =====================
    plugin_parser = subparsers.add_parser('plugin', help='Run a plugin')
    plugin_parser.add_argument('plugin_name', help=f'Plugin name. Available: {get_available_plugins()}')
    plugin_parser.add_argument('plugin_args', nargs=argparse.REMAINDER,
                              help='Arguments passed to the plugin')

    # Parse args
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    # Handle plugin command specially - needs dynamic argument parsing
    if args.command == 'plugin':
        plugin_args = getattr(args, 'plugin_args', [])
        return _handle_plugin_command(args.plugin_name, plugin_args)

    # Execute the command
    try:
        if args.command == 'stage1':
            return _run_stage1(args)
        elif args.command == 'stage2':
            return _run_stage2(args)
        elif args.command == 'stage3-spectral':
            return _run_stage3(args, 'original')
        elif args.command == 'stage3-proj-mds':
            return _run_stage3(args, 'proj_mds')
        elif args.command == 'stage3-proj-kernel':
            return _run_stage3(args, 'proj_kernel')
        else:
            parser.print_help()
            return 1
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


def _handle_plugin_command(plugin_name: str, remaining_args: list) -> int:
    """Handle the plugin subcommand."""
    try:
        # Load the plugin
        plugin = load_plugin(plugin_name)
        validate_plugin(plugin)

        # Create a new parser for the plugin
        plugin_arg_parser = argparse.ArgumentParser(
            prog=f'potentia plugin {plugin_name}',
            description=f'Plugin: {plugin_name}'
        )

        # Let the plugin add its arguments
        plugin.setup_parser(plugin_arg_parser)

        # Parse the remaining arguments
        plugin_args = plugin_arg_parser.parse_args(remaining_args)

        # Load input data
        if hasattr(plugin_args, 'input'):
            input_path = Path(plugin_args.input)
            if not input_path.exists():
                print(f"Error: Input file not found: {plugin_args.input}")
                return 1
            print(f"Loading data from {plugin_args.input}...")
            adata = sc.read_h5ad(plugin_args.input)
        else:
            print("Error: Plugin requires input file")
            return 1

        # Run the plugin
        print(f"Running plugin '{plugin_name}'...")
        result = plugin.run(adata, plugin_args)

        print(f"Plugin '{plugin_name}' completed successfully!")
        return 0

    except ImportError as e:
        print(f"Error: {e}")
        print(f"Available plugins: {get_available_plugins()}")
        return 1
    except Exception as e:
        print(f"Error running plugin: {e}")
        import traceback
        traceback.print_exc()
        return 1


def _run_stage1(args) -> int:
    """Run Stage 1 only."""
    from .core.stage1_graph import GraphBuilder

    # Validate input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        return 1

    if Path(args.output).exists() and not args.force:
        print(f"Error: Output file exists. Use --force to overwrite")
        return 1

    # Load data
    print(f"Loading data from {args.input}...")
    adata = sc.read_h5ad(args.input)

    # Preprocessing if needed
    if args.preprocess or 'X_pca' not in adata.obsm:
        print("Running preprocessing...")
        print("  - Quality control (filtering cells and genes)...")
        sc.pp.filter_cells(adata, min_genes=200)
        sc.pp.filter_genes(adata, min_cells=3)

        print("  - Normalization and log transformation...")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

        print(f"  - Selecting {args.n_top_genes} highly variable genes...")
        sc.pp.highly_variable_genes(adata, n_top_genes=args.n_top_genes)

        print(f"  - PCA with {args.n_pcs} components...")
        sc.pp.pca(adata, n_comps=args.n_pcs)

    # Run Stage 1
    print(f"Running Stage 1 with n_neighbors={args.n_neighbors}...")
    builder = GraphBuilder(n_neighbors=args.n_neighbors, use_gpu=not args.no_gpu)
    P, distances, indices = builder.build_diffusion_operator(adata.obsm['X_pca'])

    # Store results
    # Store in potentia['stage1'] format for plugin compatibility
    if 'potentia' not in adata.uns:
        adata.uns['potentia'] = {}
    adata.uns['potentia']['stage1'] = {
        'n_neighbors': args.n_neighbors,
        'use_gpu': not args.no_gpu,
        'indices': indices.tolist(),  # Save neighbor indices for plugins
        'P': P,  # Save transition matrix for plugins
    }
    # Also store in legacy format for backwards compatibility
    adata.uns['potentia_stage1'] = {
        'n_neighbors': args.n_neighbors,
        'use_gpu': not args.no_gpu
    }
    adata.obsp['distances'] = P  # Store diffusion operator

    print(f"Saved {indices.shape[1]} neighbor indices per cell")
    print(f"Diffusion operator shape: {P.shape}, nnz: {P.nnz}")

    # Save results
    print(f"Saving results to {args.output}...")
    adata.write_h5ad(args.output)

    print("Stage 1 completed successfully!")
    return 0


def _run_stage2(args) -> int:
    """Run Stage 2 only."""
    from .core.stage2_spectral import SpectralDynamicsExtractor

    # Validate input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        return 1

    if Path(args.output).exists() and not args.force:
        print(f"Error: Output file exists. Use --force to overwrite")
        return 1

    # Load data
    print(f"Loading data from {args.input}...")
    adata = sc.read_h5ad(args.input)

    if 'X_pca' not in adata.obsm:
        print("Error: X_pca not found. Please run Stage 1 first.")
        return 1

    # Get diffusion operator from Stage 1 or reconstruct
    if 'distances' in adata.obsp:
        P = adata.obsp['distances']
    else:
        print("Warning: No precomputed diffusion operator found. Running Stage 1...")
        from .core.stage1_graph import GraphBuilder
        builder = GraphBuilder(n_neighbors=30)
        P, _, _ = builder.build_diffusion_operator(adata.obsm['X_pca'])

    # Run Stage 2
    print(f"Running Stage 2 with n_slow_features={args.n_slow_features}...")
    extractor = SpectralDynamicsExtractor(
        n_slow_features=args.n_slow_features,
        n_spectral_decomposition_features=args.n_spectral_features
    )
    spectral_results = extractor.extract_spectral_dynamics(P, adata.obsm['X_pca'])

    # Store results
    adata.obsm['X_phi'] = spectral_results['eigvecs_right']
    adata.obsm['X_psi'] = spectral_results['eigvecs_left']

    # Store potential and vector field
    U = spectral_results['U']
    b = spectral_results['b']

    # Store potential in obs (1D array)
    adata.obs['potential'] = U

    # Store vector field in obsm (2D array)
    adata.obsm['vector_field'] = b

    # Store in potentia['stage2'] format for plugin compatibility
    if 'potentia' not in adata.uns:
        adata.uns['potentia'] = {}
    adata.uns['potentia']['stage2'] = {
        'eigenvalues': spectral_results['eigvals'].tolist(),
        'n_slow_features': args.n_slow_features,
        'U': U,  # Store as numpy array
        'b': b,  # Store as numpy array
        'time_scales': spectral_results['time_scales'],
        'pi': spectral_results['pi'],
    }

    # Also store in legacy format for backwards compatibility
    adata.uns['potentia_stage2'] = {
        'eigenvalues': spectral_results['eigvals'].tolist(),
        'n_slow_features': args.n_slow_features,
        'U': U.tolist(),  # Store potential
        'b': b.tolist() if b.ndim == 2 else [[x] for x in b],  # Store vector field
        'time_scales': spectral_results['time_scales'].tolist(),
        'pi': spectral_results['pi'].tolist(),
    }

    # Print summary
    print(f"Potential range: [{np.min(U):.4f}, {np.max(U):.4f}]")
    print(f"Vector field shape: {b.shape}")

    # Save results
    print(f"Saving results to {args.output}...")
    adata.write_h5ad(args.output)

    print("Stage 2 completed successfully!")
    return 0


def _run_stage3(args, method: str) -> int:
    """Run Stage 3 with specified method."""
    from .core.stage3 import get_embedding_method

    # Validate input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        return 1

    if Path(args.output).exists() and not args.force:
        print(f"Error: Output file exists. Use --force to overwrite")
        return 1

    # Load data
    print(f"Loading data from {args.input}...")
    adata = sc.read_h5ad(args.input)

    if 'X_phi' not in adata.obsm:
        print("Error: Spectral results not found. Please run Stage 2 first.")
        return 1

    # Reconstruct spectral results
    spectral_results = {
        'eigvecs_right': adata.obsm['X_phi'],
        'eigvecs_left': adata.obsm.get('X_psi', adata.obsm['X_phi']),  # fallback
        'eigvals': np.array(adata.uns.get('potentia_stage2', {}).get('eigenvalues', [1.0] * adata.obsm['X_phi'].shape[1])),
        'n_slow_features': adata.uns.get('potentia_stage2', {}).get('n_slow_features', 10),
    }

    # Run Stage 3
    print(f"Running Stage 3 ({method})...")

    # Build kwargs for embedding method
    embedder_kwargs = {
        'diffusion_time': args.diffusion_time,
        'n_landmarks': getattr(args, 'n_landmarks', 5000)
    }

    # Add kernel parameters for proj_kernel method
    if method == 'proj_kernel':
        embedder_kwargs['kernel_mode'] = getattr(args, 'kernel_mode', 'angular')
        embedder_kwargs['kernel_sigma'] = getattr(args, 'kernel_sigma', 0.5)
        embedder_kwargs['radial_mode'] = getattr(args, 'radial_mode', 'log')
        embedder_kwargs['radial_scale'] = getattr(args, 'radial_scale', 1.0)

    embedder = get_embedding_method(method, **embedder_kwargs)
    embedding = embedder.compute_embedding(spectral_results)

    # Store results
    adata.obsm['X_potentia'] = embedding

    # Store u_pca if available (proj_kernel with angular mode)
    if hasattr(embedder, 'u_pca_') and embedder.u_pca_ is not None:
        adata.obsm['X_u_pca'] = embedder.u_pca_

    # ============================================================
    # Compute 2D vector field in embedding space (if applicable)
    # ============================================================
    if embedding.shape[1] == 2:
        print("\n" + "="*60)
        print("Computing 2D vector field in embedding space...")
        from sklearn.neighbors import NearestNeighbors

        Y_embed = embedding.copy()
        U = adata.obs['potential'].values.copy()
        k_2d = 15  # Number of neighbors for 2D gradient estimation

        def estimate_vector_field_2d(Y, U, k):
            """Estimate vector field in 2D embedding space."""
            n = Y.shape[0]
            b = np.zeros((n, 2))
            nbrs = NearestNeighbors(n_neighbors=k).fit(Y)
            distances, indices = nbrs.kneighbors(Y)

            for i in range(n):
                neigh = indices[i, 1:]  # Exclude self
                if len(neigh) < 3:  # Need at least 3 points for stability
                    continue
                Y_neigh = Y[neigh]
                U_neigh = U[neigh]
                dY = Y_neigh - Y[i]
                dU = U_neigh - U[i]

                # Weights: inverse distance
                w = 1.0 / (distances[i, 1:] + 1e-8)
                W = np.diag(w)
                A = W @ dY
                b_vec = W @ dU

                reg = 1e-6 * np.eye(2)  # 2D regularization
                try:
                    grad = np.linalg.solve(A.T @ A + reg, A.T @ b_vec)
                    b[i] = -grad
                except np.linalg.LinAlgError:
                    continue
            return b

        b_2d = estimate_vector_field_2d(Y_embed, U, k=k_2d)
        # Convention: 2D reduced data uses X_ prefix
        adata.obsm['X_vector_field'] = b_2d

        # Compute vector field magnitude
        vf_mag_2d = np.linalg.norm(b_2d, axis=1)
        adata.obs['vf_magnitude_2d'] = vf_mag_2d
        print(f"2D vector field magnitude range: {vf_mag_2d.min():.3f} ~ {vf_mag_2d.max():.3f}")
        print(f"Non-zero vectors: {np.sum(vf_mag_2d > 0)} / {len(vf_mag_2d)}")

    # Save results
    print(f"Saving results to {args.output}...")
    adata.write_h5ad(args.output)

    print(f"Stage 3 ({method}) completed successfully!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
