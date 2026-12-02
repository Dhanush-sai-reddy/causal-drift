"""Exploratory check on Tuebingen cause-effect pairs (NOT used in results: 2-node PC cannot orient)."""
import zipfile
import pandas as pd
import sys
sys.path.insert(0, 'causaltwin')
from causaltwin.src import discover

with zipfile.ZipFile('causaltwin/data/tuebingen_pairs.zip') as z:
    meta = z.read('pairmeta.txt').decode('utf-8')
    lines = [l.strip() for l in meta.strip().split('\n')]
    
    results = []
    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            continue
        pair_id = parts[0]  # e.g., '0001'
        
        # Read data
        try:
            content = z.read(f'{pair_id}.txt').decode('utf-8')
        except:
            continue
        
        # Parse data - two columns
        rows = []
        for line_data in content.strip().split('\n'):
            vals = line_data.strip().split()
            if len(vals) == 2:
                try:
                    rows.append([float(vals[0]), float(vals[1])])
                except:
                    pass
        
        if len(rows) < 10:
            continue
            
        df = pd.DataFrame(rows, columns=['x', 'y'])
        
        # Get ground truth from description file
        try:
            desc = z.read(f'{pair_id}_des.txt').decode('utf-8')
            if 'ground truth: x --> y' in desc:
                truth = 'x->y'
            elif 'ground truth: y --> x' in desc:
                truth = 'y->x'
            else:
                continue
        except:
            continue
        
        # Run PC
        result = discover.learn_structure_ensemble(df, alpha=0.05, n_bootstrap=20, 
                                                    stability_threshold=0.5, 
                                                    indep_test='fisherz', seed=0)
        
        # Check direction - look at learned edges
        learned_edges = set(result.graph.edges())
        
        # Determine predicted direction
        predicted = None
        if ('x', 'y') in learned_edges:
            predicted = 'x->y'
        elif ('y', 'x') in learned_edges:
            predicted = 'y->x'
        
        results.append((pair_id, truth, predicted))
    
    print(f'Total pairs processed: {len(results)}')
    print()
    
    correct = 0
    total = 0
    for pair_id, truth, pred in results:
        if truth == predicted:
            correct += 1
        total += 1
        status = 'OK' if truth == pred else 'WRONG'
        print(f'{pair_id}: truth={truth}, predicted={pred} [{status}]')
    
    print()
    print(f'OVERALL: {correct}/{total} correct ({100*correct/total:.1f}%)')
