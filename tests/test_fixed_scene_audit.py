from scripts.core.audit_thesis_ppo_fixed_scenes import summarize_samples


def test_bootstrap_uses_first_n_minus_one_rewards_and_last_state_value():
    def row(reward,value,gap=.04,collision=False):
        return dict(reward=reward,value=value,process_envelope_minimum_m=gap,
                    obstacle_collision=collision,environment_collision=False,self_collision=False)
    a=[row(2,10),row(999,20)]
    b=[row(4,10,.02),row(999,20,collision=True)]
    result=summarize_samples([a,b],.5,.03)
    assert result['bootstrapped_target_mean']==13.
    assert result['bootstrap_bias_mean']==3.
    assert result['no_contact_episodes']==1
    assert result['margin_satisfied_episodes']==1
    assert result['target_standard_error']==1.
