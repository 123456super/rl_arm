from unittest.mock import patch
import mujoco
import numpy as np
import pytest
from rl_risk_sac.simulation import mujoco_backend as sim, distance_pairs
from rl_risk_sac.robots.ur5_envelopes import EnvelopeDistanceQuery, EnvelopeState
from rl_risk_sac.simulation.obstacle_primitives import sample_half_extents


def test_native_contacts_and_fallback_match_scalar_for_cutoffs_and_overlap():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="capsule" size=".1 .2"/><geom type="box" size=".1 .1 .1" pos=".05 0 0"/><geom type="sphere" size=".1" pos="1 0 0"/></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    plan=distance_pairs.DistancePairs([0,0,1],[1,2,2],model.ngeom)
    for cutoff in [.03,.2,100.]:
        points=np.zeros((3,6));distances=np.array([mujoco.mj_geomDistance(model,data,int(a),int(b),cutoff,points[i]) for i,(a,b) in enumerate(zip(plan.first,plan.second))])
        for fallback in [False,True]:
            context=patch.object(distance_pairs,'_native_library',return_value=None) if fallback else patch.object(distance_pairs,'_native_error',None)
            with context:
                actual=plan.evaluate_contacts(model,data,cutoff)
            np.testing.assert_array_equal(actual[0],distances);np.testing.assert_array_equal(actual[1],points)


@pytest.mark.parametrize('cache_size,count',[(256,0),(256,1),(256,8),(12,17)])
def test_batch_closest_points_matches_scalar_all_shapes_and_cache_lifecycles(cache_size,count):
    rng=np.random.default_rng(8789);query=EnvelopeDistanceQuery(cache_size);reference=EnvelopeDistanceQuery()
    envs=[EnvelopeState(rng.uniform(-.2,.2,3),rng.uniform(-.2,.2,3),.06,str(i),'link',['sphere','cylinder','capsule'][i%3],(1.,0.,0.)) for i in range(8)]
    kinds=['box','sphere','cylinder','capsule','ellipsoid','polyhedron_octahedron','polyhedron_prism','polyhedron_beveled']
    try:
        for frame in range(4):
            boxes=[(rng.uniform(-.2,.2,3)+(i%2)*.4,sample_half_extents(kinds[i%len(kinds)],rng.uniform(.04,.15,3)),sim.getQuaternionFromEuler(rng.uniform(-3.,3.,3)),kinds[i%len(kinds)]) for i in range(count)]
            actual=query.closest_points_many(envs,boxes)
            expected=[reference.closest_points(envs,pos,half,quat,obstacle_kind=kind) for pos,half,quat,kind in boxes]
            for a,b in zip(actual,expected,strict=True):
                for x,y in zip(a,b,strict=True):
                    for v,w in zip(x,y,strict=True):np.testing.assert_array_equal(v,w)
            assert len(query.shapes)<=cache_size
            if actual:actual[0][0][0][...]=999
            envs[0].end[0]+=.02
    finally:query.close();reference.close()


def test_moving_snapshot_reuses_static_rows_and_tracks_dynamic_content():
    boxes=[(np.zeros(3),np.ones(3)*.1,np.array([0.,0.,0.,1.])),(np.ones(3),np.ones(3)*.2,np.array([0.,0.,0.,1.]))]
    prepared=sim.prepareMovingEnvelopeObbs(boxes,[0]);first=prepared.snapshot
    assert prepared.update([boxes[0]]) is first
    boxes[0][0][0]+=.1
    second=prepared.update([boxes[0]])
    assert second is not first and second.boxes[1] is first.boxes[1]
    assert second.keys[1] is first.keys[1]
    boxes[0][0][0]+=.2
    assert second.boxes[0][0][0]!=boxes[0][0][0]
    assert prepared.update([boxes[0]]) is not second
    assert all(not v.flags.writeable for box in prepared.snapshot.boxes for v in box)
