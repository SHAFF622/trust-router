"""
Prediction check: can a model predict a measured peptide property (say, red
blood cell lysis) on sequences it has never seen?

  split.by_identity     hold out whole families of similar sequences
  baseline.fit_predict  the simple model any claimed model has to beat
  grade.grade           score the predictions against the measurements
"""
