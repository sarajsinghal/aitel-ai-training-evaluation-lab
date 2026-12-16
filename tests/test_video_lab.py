import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from aitel import db, video_lab as vl

class VideoLabTests(unittest.TestCase):
    def setUp(self):
        self.old_db=db.DB_PATH; self.old_media=vl.MEDIA_ROOT
        self.tmp=tempfile.TemporaryDirectory(); root=Path(self.tmp.name)
        db.DB_PATH=root/'test.db'; vl.MEDIA_ROOT=root/'media'
        db.init_db(); vl.init_video_db()
        self.video=root/'sample.mp4'
        writer=cv2.VideoWriter(str(self.video),cv2.VideoWriter_fourcc(*'mp4v'),10.0,(64,48))
        for i in range(20):
            frame=np.zeros((48,64,3),dtype=np.uint8); frame[:,:]=(i*8,40,180); writer.write(frame)
        writer.release(); self.data=self.video.read_bytes()
        self.asset=vl.add_video('sample.mp4',self.data,'tester')
    def tearDown(self):
        db.DB_PATH=self.old_db; vl.MEDIA_ROOT=self.old_media; self.tmp.cleanup()
    def task(self, count=1):
        labels={self.asset['id']:'A'}
        if count>1:
            other=vl.add_video('sample2.mp4',self.data+b'2','tester')
            labels[other['id']]='B'
        return vl.create_video_task('Pick up cup','robot_gripper_pick','Cup on table',['approach','contact','lift'],'tester',labels)
    def test_upload_validation_metadata_and_dedup(self):
        self.assertEqual(vl.inspect_video(self.asset['file_path'])['frame_count'],20)
        self.assertEqual(self.asset['width'],64); self.assertAlmostEqual(self.asset['duration_seconds'],2.0)
        self.assertEqual(vl.add_video('copy.mp4',self.data,'tester')['id'],self.asset['id'])
        with self.assertRaises(vl.VideoValidationError): vl.validate_upload('clip.avi',100)
        with self.assertRaises(vl.VideoValidationError): vl.validate_upload('clip.mp4',vl.MAX_VIDEO_BYTES+1)
        before={p.name for p in vl.MEDIA_ROOT.iterdir()}
        with self.assertRaises(vl.VideoValidationError): vl.add_video('bad.mp4',b'bad','tester')
        self.assertEqual({p.name for p in vl.MEDIA_ROOT.iterdir()},before)
    def test_frame_extraction_and_timestamp_bounds(self):
        image,idx=vl.extract_frame(self.asset['file_path'],0.5)
        self.assertEqual(idx,5); self.assertTrue(image.startswith(b'\xff\xd8'))
        with self.assertRaises(vl.VideoValidationError): vl.extract_frame(self.asset['file_path'],3)
    def test_events_notes_errors_and_timestamp_validation(self):
        task=self.task(); ev,_=vl.extract_frame(self.asset['file_path'],0.5); evidence=vl.MEDIA_ROOT/'evidence'/'evidence.jpg'; evidence.parent.mkdir(parents=True,exist_ok=True); evidence.write_bytes(ev)
        eid=vl.save_event(task,self.asset['id'],0.5,'Initial contact','visible contact',str(evidence),5,'tester')
        vl.save_annotation(task,self.asset['id'],0.5,'Cup starts moving',str(evidence),5,'tester')
        evidence.write_bytes(vl.extract_frame(self.asset['file_path'],1.0)[0])
        err=vl.save_error(task,self.asset['id'],1.0,'Premature object movement','Major','Cup rises before visible contact','Contact','Cup rises', 'Sequence broken',str(evidence),10,'tester')
        self.assertTrue(eid and err)
        stored=db.rows("SELECT timestamp_seconds,frame_index FROM physical_error_records WHERE id=?",(err,))[0]
        self.assertEqual(stored['frame_index'],10); self.assertAlmostEqual(stored['timestamp_seconds'],1.0)
        with self.assertRaises(ValueError): vl.save_event(task,self.asset['id'],5,'Other','out of range',None,50,'tester')
        other_task=vl.create_video_task('Different task','custom','Other start',[],'tester',{self.asset['id']:'A'})
        with self.assertRaises(ValueError): vl.save_event(other_task,self.asset['id'],0.5,'Other','not attached to this task',None,5,'tester')
    def test_evaluation_preference_review_report_exports(self):
        task=self.task(2); assets=db.rows("SELECT a.* FROM video_assets a JOIN video_task_assets ta ON ta.asset_id=a.id WHERE ta.task_id=? ORDER BY a.id",(task,)); rubric=vl.rows("SELECT id FROM video_rubrics WHERE name='Physical Interaction Core'")[0]['id']; criteria=vl.rows('SELECT id FROM video_rubric_criteria WHERE rubric_id=?',(rubric,))
        scores={c['id']:('Not observable','') for c in criteria}; scores[criteria[0]['id']]=('Pass','Contact visible at 0.5s')
        frame_path=vl.MEDIA_ROOT/'evidence'/'evidence.jpg'; frame_path.parent.mkdir(parents=True,exist_ok=True); frame_path.write_bytes(vl.extract_frame(self.asset['file_path'],0.8)[0])
        vl.save_error(task,self.asset['id'],0.8,'Temporal inconsistency','Major','Lift precedes contact','Contact then lift','Lift at 0.8s','Temporal order is unclear',str(frame_path),8,'tester')
        evaluation=vl.save_evaluation(task,self.asset['id'],rubric,'Partial pass',0.8,False,'Accept with concerns','Cup moves at 0.8s before contact is clear.', 'tester',scores)
        pair=vl.save_preference(task,assets[0]['id'],assets[1]['id'],'A preferred',{'physical':3,'contact':2},'At 0.8s A shows earlier stable contact.',0.8,'tester')
        self.assertTrue(pair)
        reviewer=vl.add_review(evaluation,'reviewer','Needs correction','Timestamp needs frame check','Please confirm evidence')
        report=vl.report(evaluation)
        self.assertEqual(report['review_status'],'Needs correction'); self.assertEqual(report['reviews'][0]['id'],reviewer)
        self.assertEqual(len(report['preferences']),1)
        self.assertIn('video_uid',report); self.assertTrue(vl.export_jsonl([evaluation]).startswith('{')); self.assertIn('video_uid',vl.export_csv([evaluation]))
        with self.assertRaises(ValueError): vl.save_preference(task,assets[0]['id'],assets[1]['id'],'A preferred',{'physical':1},'',0.8,'tester')
    def test_rubric_validation(self):
        task=self.task(); rubric=vl.rows("SELECT id FROM video_rubrics WHERE name='Physical Interaction Core'")[0]['id']; criteria=vl.rows('SELECT id FROM video_rubric_criteria WHERE rubric_id=?',(rubric,))
        with self.assertRaises(ValueError): vl.save_evaluation(task,self.asset['id'],rubric,'Fail',None,False,'Reject','missing criteria scores','tester',{})
        with self.assertRaises(ValueError): vl.save_evaluation(task,self.asset['id'],rubric,'Fail',None,False,'Reject','has justification','tester',{c['id']:('Pass','') for c in criteria})

    def test_task_creation_rolls_back_if_asset_association_fails(self):
        with self.assertRaises(Exception):
            vl.create_video_task('Atomic task','custom','start',[],'tester',{9999:'A'})
        self.assertEqual(db.rows("SELECT COUNT(*) AS n FROM video_tasks WHERE description='Atomic task'")[0]['n'],0)

    def test_evidence_must_be_inside_video_evidence_folder(self):
        outside=Path(self.tmp.name)/'outside.jpg'; outside.write_bytes(b'not evidence')
        with self.assertRaises(ValueError):
            vl._require_evidence(str(outside),self.asset['id'],0)

    def test_evidence_must_match_the_selected_video_and_frame(self):
        other_path=Path(self.tmp.name)/'other.mp4'
        writer=cv2.VideoWriter(str(other_path),cv2.VideoWriter_fourcc(*'mp4v'),10.0,(64,48))
        for i in range(20):
            frame=np.zeros((48,64,3),dtype=np.uint8); frame[:,:]=(20,200-i*3,20); writer.write(frame)
        writer.release(); other=vl.add_video('other.mp4',other_path.read_bytes(),'tester')
        task=vl.create_video_task('Compare clips','custom','start',[],'tester',{self.asset['id']:'A',other['id']:'B'})
        frame_bytes,_=vl.extract_frame(self.asset['file_path'],0.5)
        evidence=vl.MEDIA_ROOT/'evidence'/'wrong-source.jpg'; evidence.parent.mkdir(parents=True,exist_ok=True); evidence.write_bytes(frame_bytes)
        with self.assertRaises(ValueError):
            vl.save_event(task,other['id'],0.5,'Other','wrong source',str(evidence),5,'tester')
        wrong_index=vl.MEDIA_ROOT/'evidence'/'wrong-index.jpg'
        wrong_index.write_bytes(vl.extract_frame(self.asset['file_path'],0.4)[0])
        with self.assertRaises(ValueError):
            vl.save_event(task,self.asset['id'],0.5,'Other','wrong frame',str(wrong_index),5,'tester')

    def test_unsubmitted_no_error_mark_can_be_cleared(self):
        task=self.task()
        vl.mark_no_visible_error(task,self.asset['id'],'tester')
        vl.clear_no_visible_error(task,self.asset['id'],'tester')
        self.assertEqual(db.rows('SELECT COUNT(*) AS n FROM video_no_error_records WHERE task_id=? AND asset_id=?',(task,self.asset['id']))[0]['n'],0)

    def test_reviewer_cannot_review_own_work_and_rejection_is_distinct(self):
        task=self.task(); rubric=vl.rows("SELECT id FROM video_rubrics WHERE name='Physical Interaction Core'")[0]['id']; criteria=vl.rows('SELECT id FROM video_rubric_criteria WHERE rubric_id=?',(rubric,))
        scores={item['id']:('Not observable','') for item in criteria}
        evaluation=vl.save_evaluation(task,self.asset['id'],rubric,'Insufficient evidence',None,True,'Insufficient visual evidence','No relevant evidence visible.','tester',scores)
        with self.assertRaises(ValueError): vl.add_review(evaluation,'tester','Approve','','')
        vl.add_review(evaluation,'reviewer','Reject','Please recheck the evidence.','Rejected for rework.')
        self.assertEqual(db.rows('SELECT review_status FROM video_evaluations WHERE id=?',(evaluation,))[0]['review_status'],'Rejected')
        vl.clear_no_visible_error(task,self.asset['id'],'reviewer')
        self.assertEqual(db.rows('SELECT COUNT(*) AS n FROM video_no_error_records WHERE task_id=? AND asset_id=?',(task,self.asset['id']))[0]['n'],0)

    def test_rubric_versions_are_atomic_and_validate_unique_criteria(self):
        criteria=[('Contact','Contact detail','Contact before movement','Major',True)]
        rubric_id,version=vl.create_rubric('Test rubric','Human rubric',criteria,'tester')
        next_id,next_version=vl.create_rubric('Test rubric','Revised rubric',criteria,'tester')
        self.assertEqual((version,next_version),(1,2))
        self.assertNotEqual(rubric_id,next_id)
        with self.assertRaises(ValueError):
            vl.create_rubric('Broken rubric','Invalid',criteria+criteria,'tester')
        self.assertEqual(db.rows("SELECT COUNT(*) AS n FROM video_rubrics WHERE name='Broken rubric'")[0]['n'],0)

    def test_template_seed_is_atomic_audited_and_repeatable(self):
        self.assertEqual(vl.seed_demo_scenarios('tester'),5)
        self.assertEqual(vl.seed_demo_scenarios('tester'),0)
        self.assertEqual(db.rows("SELECT COUNT(*) AS n FROM video_tasks WHERE task_uid LIKE 'TEMPLATE-%'")[0]['n'],5)
        self.assertEqual(db.rows("SELECT COUNT(*) AS n FROM audit_log WHERE entity='video_task_template'")[0]['n'],5)

if __name__=='__main__': unittest.main()

