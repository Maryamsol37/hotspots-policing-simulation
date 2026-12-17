"""Hot spots policing simulation for Chicago Police District 11.

Two models share one world (the same grid, data, police and policy inputs):
    hps.abm  - agent-based model (individual citizens, offenders and officers)
    hps.sd   - system dynamics model (stocks of offenders and fear, ODEs
               solved with Euler or RK2), the aggregate of the same rules.
"""
