# S51 Validate the continuous benchmark beyond one doorway geometry

The published TwoRoom trajectories use one vertical wall and one fixed doorway. Generate more than one physical layout without changing the task objective. Include the reference wall, a moved narrow doorway, a horizontal wall, and two separate doors with a thick wall. For each layout, select independent start/goal pairs with a witnessed native trajectory, both in nominal dynamics and after a hidden 60-degree rotation. Model inputs remain goal and current RGB, and scenario coordinates are only used for simulator reconstruction and evaluation.

Use matched deadlines and CEM resources. Assess both the nominal pretrained planner and the diagnostic reference given the current actuator matrix. Record actual success, first impossibility, failures outside the certificate, and rendering/source configuration. Physics qualification and model competence are different. If a pretrained controller cannot complete a layout, it cannot support a claim of forgetting on that layout yet.

The first submission was rejected by the native radius constraint for a seven-pixel half-width. The S51b rerun uses a ten-pixel half-width and keeps the exact layouts, scenes and solver budgets otherwise unchanged.
