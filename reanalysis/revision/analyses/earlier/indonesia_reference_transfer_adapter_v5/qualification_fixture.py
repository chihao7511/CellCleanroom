"""Only the full frozen generated equivalence method. Execution belongs to qualify.py GO."""
import ast
import copy
import hashlib
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def array_identity(array):
    return dict(shape=list(array.shape),dtype=str(array.dtype),sha256=hashlib.sha256(array.tobytes()).hexdigest())


def adapt_original_threads(block):
    block = copy.deepcopy(block)
    calls = [n for n in ast.walk(ast.Module(body=block,type_ignores=[])) if isinstance(n,ast.Call)
             and isinstance(n.func,ast.Name) and n.func.id == 'threadpool_limits']
    if len(calls) != 1 or calls[0].args or len(calls[0].keywords) != 1:
        raise ValueError('Expected one exact original thread context')
    keyword = calls[0].keywords[0]
    if keyword.arg != 'limits' or not isinstance(keyword.value,ast.Constant) or type(keyword.value.value) is not int or keyword.value.value != 4:
        raise ValueError('Original thread context changed')
    keyword.value.value = 1
    return block


class AdapterTests(unittest.TestCase):
    def record(self, name, value):
        self.recorder(name,value)

    def test_baseline_equivalence(self):
        import numpy as np
        import pandas as pd
        from scipy import sparse
        import baseline
        source = HERE.parent/'reference_extension_v1/run_transfer.py'
        tree = ast.parse(source.read_text())
        wanted = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('normalize','metrics','paired_contrast')]
        ns = dict(baseline.__dict__)
        exec(compile(ast.Module(body=wanted,type_ignores=[]),str(source),'exec'),ns)
        for node in wanted:
            actual = next(n for n in ast.parse((HERE/'baseline.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name == node.name)
            self.assertEqual(ast.dump(actual),ast.dump(node))
        rng = np.random.default_rng(913)
        counts = sparse.csr_matrix(rng.poisson(1.2,size=(80,65)))
        query = sparse.csr_matrix(rng.poisson(1.2,size=(18,65)))
        genes = ['gene%04d'%i for i in range(65)]
        labels = ['L0','L1','L2','L3','L4']
        manifest = pd.DataFrame({'evaluation_label':[labels[i%5] for i in range(80)]})
        x, qx = baseline.normalize(counts), baseline.normalize(query)
        print('GENERATED_STAGE normalized',flush=True)
        np.testing.assert_array_equal(x.toarray(),ns['normalize'](counts).toarray())
        self.record('NORMALIZATION_ASSERTION',dict(passed=True,counts=array_identity(counts.toarray()),query=array_identity(query.toarray()),normalized=array_identity(x.toarray()),labels=manifest.evaluation_label.tolist()))
        main = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == 'main')
        loop = next(n for n in main.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id == 'panel')
        start = next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id == 'mean' for t in n.targets))
        stop = next(i for i,n in enumerate(loop.body[start:],start) if isinstance(n,ast.With))
        block = loop.body[start:stop+1]
        block = adapt_original_threads(block)
        candidate_tree = ast.parse((HERE/'baseline.py').read_text())
        candidate = next(n for n in candidate_tree.body if isinstance(n,ast.FunctionDef) and n.name == 'fit_predict')
        if ast.dump(ast.Module(body=block,type_ignores=[])) != ast.dump(ast.Module(body=candidate.body[:-1],type_ignores=[])):
            raise ValueError('Original/candidate full block AST differs beyond explicit resource adaptation')
        expected_ns = dict(baseline.__dict__,x=x,query_x=qx,genes=genes,manifest=manifest)
        print('GENERATED_STAGE original_fit_block',flush=True)
        exec(compile(ast.Module(body=block,type_ignores=[]),str(source),'exec'),expected_ns)
        self.record('ORIGINAL_BLOCK_COMPLETE',dict(predictions=array_identity(expected_ns['predictions']),selected_genes=expected_ns['selected_genes'],variance=array_identity(expected_ns['pca'].explained_variance_ratio_)))
        print('GENERATED_STAGE adapter_fit_block',flush=True)
        predictions,selected,ratio = baseline.fit_predict(x,qx,genes,manifest)
        self.record('ADAPTER_BLOCK_COMPLETE',dict(predictions=array_identity(predictions),selected_genes=selected,variance=array_identity(ratio)))
        np.testing.assert_array_equal(predictions,expected_ns['predictions'])
        self.assertEqual(selected,expected_ns['selected_genes'])
        np.testing.assert_array_equal(ratio,expected_ns['pca'].explained_variance_ratio_)
        a = pd.DataFrame({'cell_id':['c'+str(i) for i in range(18)],'donor_id':['d'+str(i//3) for i in range(18)],'batch_id':['b'+str(i//3) for i in range(18)],'y_true':[labels[i%5] for i in range(18)],'y_pred':predictions})
        b = a.copy(); b['y_pred'] = 'L0'
        self.assertEqual(baseline.metrics(a,labels),ns['metrics'](a,labels))
        self.assertEqual(baseline.paired_contrast(a,b),ns['paired_contrast'](a,b))
        import replay
        replay.compare(replay.evaluate(a,labels),baseline.metrics(a,labels))
        replay.compare(replay.paired(a,b),baseline.paired_contrast(a,b))
        reordered = b.iloc[::-1].reset_index(drop=True)
        with self.assertRaises(ValueError):replay.paired(a,reordered)
        bad = a.copy();bad.loc[0,'y_pred']='UNKNOWN'
        with self.assertRaises(ValueError):replay.evaluate(bad,labels)
        self.record('ALL_COMPARISONS_COMPLETE',dict(prediction_array_equal=True,selected_genes_equal=True,explained_variance_array_equal=True,metric_replay_equal=True,negative_checks_passed=True))


if __name__ == '__main__':
    raise SystemExit('Use the reviewed one-shot qualify.py with exact parent GO; no standalone run')
