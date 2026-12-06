# Política de caminata del G1 (unitree_rl_gym)

`motion.pt` es la política pre-entrenada de Unitree para el G1 (TorchScript), copiada sin cambios de
[unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
`deploy/pre_train/g1/motion.pt` (commit `276801e`). Licencia BSD-3-Clause: ver `LICENSE`.

- Entrada (47): velocidad angular de la base ×0.25, gravedad proyectada, comando (vx, vy, wz) × (2, 2, 0.25),
  posiciones de las 12 articulaciones de las piernas − ángulos por defecto, velocidades ×0.05, acción anterior,
  sin/cos de la fase de marcha (período 0.8 s).
- Salida (12): objetivos de posición de las piernas = acción × 0.25 + ángulos por defecto, con PD
  (kp 100/100/100/150/40/40, kd 2/2/2/4/2/2), a 50 Hz.
- Se entrenó con el G1 de 12 grados de libertad (solo piernas). En este proyecto se usa sobre el G1 con manos de
  MuJoCo Menagerie; brazos y cintura quedan con sus actuadores de posición.

Usada por `mission/` (programa principal) y por `sim/deploy_office.py` y `sim/delivery_g1.py`.
