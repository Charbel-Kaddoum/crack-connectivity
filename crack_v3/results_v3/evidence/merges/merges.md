| Test set | Method | Merges per seed | Median gap px | Gap <= 10 px | Gap > 25 px | Bridge looks crack-like |
|---|---|---|---|---|---|---|
| DeepCrack test | Baseline U-Net | 32.7 | 7.2 | 89 % | 0 % | 48 % |
| DeepCrack test | Baseline U-Net + soft-clDice | 39.0 | 7.1 | 87 % | 1 % | 41 % |
| DeepCrack test | ResNet-34 U-Net | 63.3 | 8.5 | 73 % | 2 % | 43 % |
| DeepCrack test | ResNet-34 U-Net + external pretraining | 69.0 | 8.0 | 73 % | 2 % | 44 % |

Gap = shortest distance between the two annotated pieces a predicted piece joins. 'Crack-like' = bridge pixels at least half as dark (relative to nearby pavement) as the annotated cracks in that photo. Short, dark bridges suggest the annotation is fragmented along one physical crack; long bridges over bright pavement are true false bridges. Heuristic only.
