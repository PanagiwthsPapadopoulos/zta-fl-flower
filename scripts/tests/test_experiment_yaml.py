"""The 80 YAML configurations must describe the experiment named by each folder."""
from pathlib import Path
import unittest
import yaml

ROOT = Path(__file__).resolve().parents[2]


class ExperimentYamlTests(unittest.TestCase):
    def test_paper_queue_matrix_and_fixed_training_protocol(self):
        folders = sorted(p for p in (ROOT/'experiments_archived/paper_80').iterdir() if p.is_dir())
        self.assertEqual(len(folders),80)
        seeds = [42,123,456,789,1011]
        for folder in folders:
            with self.subTest(experiment=folder.name):
                d={p.stem:yaml.safe_load(p.read_text()) for p in folder.glob('*.yaml')}
                self.assertEqual(set(d),{'training','network','security'})
                t,n,s=d['training'],d['network'],d['security']
                group,index=map(int,folder.name.split('_')[:2])
                expected={'run_name':folder.name,'num_rounds':100,'local_epochs':5,'batch_size':128,
                          'learning_rate':.001,'random_seed':seeds[index-1], 'model_architecture':'cnnlstm',
                          'apply_smote':True,'test_split':.15,'val_split':.15,'n_classes_per':3,
                          'dataset':'cic_ids2017' if group==2 else 'unsw_nb15' if group==3 else 'edge_iiotset'}
                for key,value in expected.items(): self.assertEqual(t[key],value,key)
                for key,value in {'num_fogs':10,'uniform_edges_per_fog':10,'quantization_bits':8}.items():
                    self.assertEqual(n[key],value,key)
                expected={'label_flip_ratio':{4:.1,5:.2,6:.3}.get(group,0),
                          'grad_manip_ratio':{7:.1,8:.2,9:.3}.get(group,0),
                          'backdoor_ratio':.2 if group==10 else 0,'shap_aware_ratio':0,
                          'gradient_alpha':3 if group in (7,8,9) else 0,
                          'p_flip':.2,'backdoor_poison_fraction':.1,
                          'robustness_eval_attack':'pgd' if group>=13 else 'fgsm',
                          'benign_n_iter':20 if group>=15 else 7 if group>=13 else 1,
                          'benign_eps':.1 if group in (12,14,16) else .05,
                          'benign_adv_ratio':.3,'rollback_threshold':.8,'tpm_freshness_window':900}
                for key,value in expected.items(): self.assertEqual(s[key],value,key)


if __name__ == '__main__': unittest.main()
