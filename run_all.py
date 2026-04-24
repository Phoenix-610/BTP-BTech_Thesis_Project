"""
run_all.py — Master Runner for BNN-PUF Security Project
=========================================================
Runs the complete pipeline in sequence:

  Step 1: Train BNN on MNIST
  Step 2: Replicate paper Tables I/II/III
  Step 3: Full hardware simulation (main result)
  Step 4: Aging & SAF analysis
  Step 5: PUF stability experiment
  Step 6: Each fuzzy extractor integration test
  Step 7: Master comparison

Usage:
  python run_all.py                 # full run
  python run_all.py --skip-train    # skip training
  python run_all.py --only-compare  # only master comparison
  python run_all.py --quick         # faster (fewer trials)
"""

import subprocess, sys, os, time, argparse

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(cmd, cwd, label=None):
    label = label or cmd
    print(f"\n{'─'*60}")
    print(f"  ▶  {label}")
    print(f"{'─'*60}")
    t0  = time.time()
    ret = subprocess.run(cmd, shell=True, cwd=cwd)
    elapsed = time.time() - t0
    ok  = ret.returncode == 0
    print(f"\n  {'✓ DONE' if ok else '✗ FAILED'}  ({elapsed:.1f}s)")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-train',    action='store_true',
                        help='Skip BNN training (if models/ already exists)')
    parser.add_argument('--only-compare',  action='store_true',
                        help='Run only the master comparison')
    parser.add_argument('--quick',         action='store_true',
                        help='Quick mode (fewer trials/samples)')
    args = parser.parse_args()

    quick_flag = '--quick' if args.quick else ''
    impl       = os.path.join(ROOT, '01_paper_implementation')
    steps      = []

    if args.only_compare:
        steps.append(('python compare_all_methods.py --quick --save',
                       os.path.join(ROOT, '09_comparison'),
                       'Master comparison (all FE × all security × all BER)'))
    else:
        # Step 1: Train
        if not args.skip_train:
            steps.append(('python train_bnn.py', impl, 'Train BNN on MNIST (~5 min)'))
        else:
            print("\n  [Skipping training — using existing models/]")

        # Step 2: Paper replication
        steps.append(('python test_security.py', impl,
                       'Replicate Tables I/II/III from paper'))

        # Step 3: Full hardware simulation
        n_samples = '500' if args.quick else '2000'
        steps.append((f'python complete_simulation.py --n-samples {n_samples}',
                       impl, f'Full hardware simulation ({n_samples} samples)'))

        # Step 4: Aging & SAF analysis
        steps.append(('python aging_and_saf_analysis.py', impl,
                       'Aging and stuck-at-fault analysis'))

        # Step 4b: ReRAM visualizations
        steps.append(('python visualize_reram.py', impl,
                       'ReRAM crossbar & security visualizations (9 plots)'))

        # Step 5: PUF stability
        steps.append(('python puf_stability_experiment.py',
                       os.path.join(ROOT, '02_puf_stability'),
                       'PUF stability over time'))

        # Steps 6a-6g: Each FE integration test
        fe_dirs = [
            ('03_fuzzy_extractor_xor',          'XOR / Rep-5 fuzzy extractor'),
            ('04_fuzzy_extractor_bch',           'BCH(127,64) fuzzy extractor'),
            ('05_fuzzy_extractor_rep3',          'Repetition-3 fuzzy extractor'),
            ('06_fuzzy_extractor_rep5',          'Repetition-5 fuzzy extractor'),
            ('07_fuzzy_extractor_concatenated',  'Concatenated (Rep3+BCH)'),
            ('08_fuzzy_extractor_2d',            '2D Crossbar Syndrome'),
        ]
        for fe_dir, label in fe_dirs:
            steps.append(('python run_full_integration.py',
                           os.path.join(ROOT, fe_dir), label))

        # Step 7: Master comparison
        steps.append((f'python compare_all_methods.py {quick_flag} --save',
                       os.path.join(ROOT, '09_comparison'),
                       'Master comparison (all FE × all security × all BER)'))

    # Execute
    results = []
    for cmd, cwd, label in steps:
        ok = run(cmd, cwd, label)
        results.append((label, ok))

    # Summary
    print("\n" + "=" * 60)
    print("  PIPELINE SUMMARY")
    print("=" * 60)
    for label, ok in results:
        print(f"  {'✓' if ok else '✗'}  {label}")
    passed = sum(1 for _, ok in results if ok)
    print(f"\n  {passed}/{len(results)} steps passed")
    print("=" * 60)
    if passed == len(results):
        print("\n  All done! Check these output directories:")
        print("  • 01_paper_implementation/results/")
        print("  • 09_comparison/plots/")
        print("  • 09_comparison/results/comparison_results.json")


if __name__ == '__main__':
    main()
