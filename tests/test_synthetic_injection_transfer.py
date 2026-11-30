"""Original frozen-model transfer must retain feed, antenna, frequency and ignore axes."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from cs163_rfi.synthetic_transfer import (injection_arrays, run_injection_test,
    controlled_injection_records, NORMALIZATION)
from cs163_rfi.real_scaling import sha256
from cs163_rfi.global_cnn import make_global_features


class Checks(unittest.TestCase):
    def test_independent_feeds_and_packed_frequency_ignore(self):
        power=np.arange(8*10*16*2,dtype=np.float32).reshape(8,10,16,2)%127
        truth=np.zeros_like(power,bool);ignored=truth.copy()
        truth[3,7,14,1]=True;truth[2,7,4,0]=True;ignored[3,7,14,1]=True
        packed=np.packbits(truth,axis=2);ip=np.packbits(ignored,axis=2)
        local,y,v=injection_arrays(power,packed,ip,7,1)
        np.testing.assert_array_equal(local,power[:,7,:,1]);np.testing.assert_array_equal(y,truth[:,7,:,1])
        np.testing.assert_array_equal(v,~ignored[:,7,:,1]);self.assertFalse(v[3,14])
        _,other,_=injection_arrays(power,packed,ip,7,0);self.assertTrue(other[2,4]);self.assertFalse(other[3,14])
        mean=power.astype(np.float32).mean(axis=1,dtype=np.float32)
        features=make_global_features(local,mean[:,:,1],NORMALIZATION)
        np.testing.assert_array_equal(features[0],(local-np.float32(NORMALIZATION['local_mean']))/np.float32(NORMALIZATION['local_std']))
        np.testing.assert_array_equal(features[1],(mean[:,:,1]-np.float32(NORMALIZATION['mean_mean']))/np.float32(NORMALIZATION['mean_std']))

    def test_wrong_checkpoint_rejected_before_any_dataset_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);wrong=root/'wrong.pt';wrong.write_bytes(b'not the original synthetic weights')
            with self.assertRaisesRegex(ValueError,'Checkpoint fingerprint differs'):
                run_injection_test(wrong,root/'missing_metadata.json',root/'missing_data',root/'output',device='cpu')
            self.assertFalse((root/'output').exists())

    def test_incompatible_axes_rejected(self):
        power=np.zeros((8,10,16,2),np.uint8);mask=np.zeros((8,10,2,2),np.uint8)
        with self.assertRaises(ValueError):injection_arrays(power[:,:9],mask,mask,0,0)
        with self.assertRaises(ValueError):injection_arrays(power,mask[:,:,:1],mask,0,0)
        with self.assertRaises(ValueError):injection_arrays(power,mask,mask,0,2)

    def test_full_array_decoder_keeps_physical_target_and_feed(self):
        power=np.zeros((8,96,16,2),np.uint8)
        power[:,91,:,0]=23;power[:,91,:,1]=47
        truth=np.zeros_like(power,bool);ignored=truth.copy()
        truth[3,91,14,1]=True;ignored[2,91,4,1]=True
        packed=np.packbits(truth,axis=2);ip=np.packbits(ignored,axis=2)
        local,y,v=injection_arrays(power,packed,ip,91,1)
        np.testing.assert_array_equal(local,power[:,91,:,1])
        np.testing.assert_array_equal(y,truth[:,91,:,1])
        np.testing.assert_array_equal(v,~ignored[:,91,:,1])
        self.assertEqual(local[0,0],47)
        with self.assertRaises(ValueError):injection_arrays(power,packed,ip,96,1)

    def controlled_fixture(self, root):
        """Tiny payloads exercise protocol guards; native geometry has separate tests."""
        dataset=root/'data';records=[];indexed=[]
        for i in range(240):
            ident=f'{i:05d}';folder=dataset/'recordings'/ident;folder.mkdir(parents=True)
            split='train' if i<200 else ('val' if i<220 else 'test')
            metadata=dict(shape=[4096,96,384,2],antenna_index=list(range(96)),bad_antennas=[7])
            (folder/'recording.json').write_text(json.dumps(metadata))
            hashes={}
            for name in ('power.npy','rfi_mask.npy','ignore_mask.npy'):
                (folder/name).write_bytes(b'fixture')
                hashes[name]=dict(new_sha256=sha256(folder/name))
            mapping=[dict(old_axis=j,physical_antenna=j+10,new_axis=j+10) for j in range(10)]
            records.append(dict(recording=ident,split=split,seed=[163,i],
                byte_exact=True,full_scene_metadata_parity=True,
                new_metadata_sha256=sha256(folder/'recording.json'),
                context_good_axes=[a for a in range(96) if a!=7],bad_physical_axes=[7],
                physical_target_mapping=mapping,array_sha256=hashes))
            indexed.extend(dict(recording_id=i,antenna=j+10) for j in range(10))
        protocol=root/'target_context_protocol.json'
        (root/'preflight.json').write_text('{}')
        preflight_sha=sha256(root/'preflight.json')
        content=dict(passed=True,records=records,preflight_sha256=preflight_sha,
                     target_views_per_feed=dict(train=2000,val=200,test=200))
        protocol.write_text(json.dumps(content))
        receipt=dict(passed=True,protocol_sha256=sha256(protocol),preflight_sha256=preflight_sha,
            shape=[4096,96,384,2],
            recordings=240,all_original_targets_byte_exact=True,
            all_full_scene_metadata_parity=True,all_bad_catalog_indices_and_ignore_masks_equal=True)
        (root/'verification.json').write_text(json.dumps(receipt))
        return dataset,protocol,pd.DataFrame(indexed),content,receipt

    def test_controlled_protocol_preserves_targets_and_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            dataset,protocol,indexed,content,receipt=self.controlled_fixture(root)
            with patch('cs163_rfi.run_rfi_levels_experiment.native_index',return_value=indexed):
                records=controlled_injection_records(dataset,protocol)
                self.assertEqual(len(records),20)
                self.assertEqual([m['new_axis'] for m in records[0][2]],list(range(10,20)))
                self.assertNotIn(7,records[0][3])
                payload=dataset/'recordings/00220/power.npy'
                payload.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'payload changed'):
                    controlled_injection_records(dataset,protocol)
                payload.write_bytes(b'fixture')
                # Even a receipt rebound to edited JSON cannot bypass semantic checks.
                content['records'][220]['context_good_axes'].append(7)
                protocol.write_text(json.dumps(content))
                receipt['protocol_sha256']=sha256(protocol)
                (root/'verification.json').write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError,'context membership'):
                    controlled_injection_records(dataset,protocol)

    def test_controlled_protocol_requires_receipt_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset,protocol,_,_,_=self.controlled_fixture(Path(tmp))
            protocol.write_text(protocol.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'receipt or protocol identity'):
                controlled_injection_records(dataset,protocol)


if __name__=='__main__':unittest.main()
