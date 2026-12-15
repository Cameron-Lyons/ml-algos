#include "ml/models/detail/factory_hooks.h"
#include "ml/models/detail/model_context.h"
#include "ml/models/interfaces.h"

#include <optional>

#include "ml/pipeline/splits.h"

namespace ml::models::detail {

std::expected<Regressor, std::string>
MakeBaseRegressor(const BaseEstimatorSpec &spec) {
  return std::visit(
      [&](const auto &value) -> std::expected<Regressor, std::string> {
        return MakeRegressor(EstimatorSpec(value));
      },
      spec);
}

std::expected<Classifier, std::string>
MakeBaseClassifier(const BaseEstimatorSpec &spec, std::size_t class_count) {
  return std::visit(
      [&](const auto &value) -> std::expected<Classifier, std::string> {
        return MakeClassifier(EstimatorSpec(value), class_count);
      },
      spec);
}

template <typename T>
std::vector<T> SelectByIndices(std::span<const T> values,
                               std::span<const std::size_t> indices) {
  std::vector<T> selected;
  selected.reserve(indices.size());
  for (std::size_t index : indices) {
    selected.push_back(values[index]);
  }
  return selected;
}

template <typename Model, typename MakeModel>
std::expected<std::vector<Model>, std::string>
MakeBaseModels(std::span<const BaseEstimatorSpec> specs, MakeModel make_model) {
  if (specs.empty()) {
    return std::unexpected("ensemble requires at least one base estimator");
  }
  std::vector<Model> models;
  models.reserve(specs.size());
  for (const auto &spec : specs) {
    auto model = make_model(spec);
    if (!model) {
      return std::unexpected(model.error());
    }
    models.push_back(std::move(*model));
  }
  return models;
}

std::expected<std::vector<Regressor>, std::string>
MakeBaseRegressors(std::span<const BaseEstimatorSpec> specs) {
  return MakeBaseModels<Regressor>(specs, MakeBaseRegressor);
}

std::expected<std::vector<Classifier>, std::string>
MakeBaseClassifiers(std::span<const BaseEstimatorSpec> specs,
                    std::size_t class_count) {
  return MakeBaseModels<Classifier>(specs, [class_count](const auto &spec) {
    return MakeBaseClassifier(spec, class_count);
  });
}

template <typename Model> std::string SaveModelStateChunk(const Model &model) {
  const auto state = model.SaveState();
  const std::string payload = state ? *state : "";
  return std::format("{}\n{}", payload.size(), payload);
}

template <typename Model>
std::expected<void, std::string>
LoadModelStateChunk(StateReader &reader, Model &model,
                    std::string_view size_error, std::string_view size_label,
                    std::string_view state_error) {
  return reader.ReadLine(size_error)
      .and_then([size_label](std::string_view line) {
        return ParseNumber<std::size_t>(line, size_label);
      })
      .and_then([&reader, state_error](std::size_t size) {
        return reader.ReadChunk(size, state_error);
      })
      .and_then([&model](std::string_view buffer) {
        return model.LoadState(buffer);
      });
}

template <typename Model>
std::string SaveModelStates(const std::vector<Model> &models) {
  std::string out = std::format("{}\n", models.size());
  for (const auto &model : models) {
    out += SaveModelStateChunk(model);
  }
  return out;
}

template <typename Model>
std::expected<void, std::string> LoadModelStates(StateReader &reader,
                                                 std::vector<Model> &models,
                                                 std::string_view role) {
  return reader.ReadLine(std::format("invalid ensemble {} count", role))
      .and_then([role](std::string_view line) {
        return ParseNumber<std::size_t>(line,
                                        std::format("ensemble {} count", role));
      })
      .and_then([&](std::size_t count) -> std::expected<void, std::string> {
        if (count != models.size()) {
          return std::unexpected(
              std::format("ensemble {} count mismatch", role));
        }
        const std::string size_error =
            std::format("invalid ensemble {} state size", role);
        const std::string size_label =
            std::format("ensemble {} state size", role);
        const std::string state_error =
            std::format("invalid ensemble {} state", role);
        for (auto &model : models) {
          if (auto loaded = LoadModelStateChunk(reader, model, size_error,
                                                size_label, state_error);
              !loaded) {
            return std::unexpected(loaded.error());
          }
        }
        return {};
      });
}
class VotingRegressorModel {
public:
  explicit VotingRegressorModel(VotingRegressorSpec spec) : spec_(spec) {}

  std::string_view name() const { return "voting_regressor"; }

  std::expected<void, std::string> Fit(const DenseMatrix &features,
                                       std::span<const double> targets) {
    auto models = MakeBaseRegressors(spec_.estimators);
    if (!models) {
      return std::unexpected(models.error());
    }
    estimators_ = std::move(*models);
    for (auto &model : estimators_) {
      if (auto status = model.Fit(features, targets); !status) {
        return std::unexpected(status.error());
      }
    }
    return {};
  }

  std::expected<Vector, std::string>
  Predict(const DenseMatrix &features) const {
    if (estimators_.empty()) {
      return std::unexpected("voting regressor is not fitted");
    }
    auto first = estimators_.front().Predict(features);
    if (!first) {
      return std::unexpected(first.error());
    }
    Vector predictions = *first;
    for (std::size_t index = 1; index < estimators_.size(); ++index) {
      auto next = estimators_[index].Predict(features);
      if (!next) {
        return std::unexpected(next.error());
      }
      for (std::size_t row = 0; row < predictions.size(); ++row) {
        predictions[row] += (*next)[row];
      }
    }
    for (double &value : predictions) {
      value /= static_cast<double>(estimators_.size());
    }
    return predictions;
  }

  EstimatorSpec spec() const { return spec_; }

  std::expected<std::string, std::string> SaveState() const {
    return SaveModelStates(estimators_);
  }

  std::expected<void, std::string> LoadState(std::string_view state) {
    auto models = MakeBaseRegressors(spec_.estimators);
    if (!models) {
      return std::unexpected(models.error());
    }
    estimators_ = std::move(*models);
    StateReader reader(state);
    return LoadModelStates(reader, estimators_, "regressor");
  }

private:
  VotingRegressorSpec spec_;
  std::vector<Regressor> estimators_;
};

class VotingClassifierModel {
public:
  VotingClassifierModel(VotingClassifierSpec spec, std::size_t class_count)
      : spec_(spec), class_count_(class_count) {}

  std::string_view name() const { return "voting_classifier"; }

  std::expected<void, std::string> Fit(const DenseMatrix &features,
                                       std::span<const int> labels) {
    auto models = MakeBaseClassifiers(spec_.estimators, class_count_);
    if (!models) {
      return std::unexpected(models.error());
    }
    estimators_ = std::move(*models);
    for (auto &model : estimators_) {
      if (auto status = model.Fit(features, labels); !status) {
        return std::unexpected(status.error());
      }
    }
    return {};
  }

  std::expected<LabelVector, std::string>
  Predict(const DenseMatrix &features) const {
    if (spec_.use_proba) {
      return PredictArgMax(PredictProba(features));
    }
    if (estimators_.empty()) {
      return std::unexpected("voting classifier is not fitted");
    }
    LabelVector predictions(features.rows(), 0);
    for (std::size_t row = 0; row < features.rows(); ++row) {
      Vector votes(class_count_, 0.0);
      for (const auto &model : estimators_) {
        auto predicted = model.Predict(features);
        if (!predicted) {
          return std::unexpected(predicted.error());
        }
        ++votes[static_cast<std::size_t>((*predicted)[row])];
      }
      predictions[row] =
          static_cast<int>(std::ranges::max_element(votes) - votes.begin());
    }
    return predictions;
  }

  std::expected<DenseMatrix, std::string>
  PredictProba(const DenseMatrix &features) const {
    if (estimators_.empty()) {
      return std::unexpected("voting classifier is not fitted");
    }
    auto first = estimators_.front().PredictProba(features);
    if (!first) {
      return std::unexpected(first.error());
    }
    DenseMatrix probabilities = *first;
    for (std::size_t index = 1; index < estimators_.size(); ++index) {
      auto next = estimators_[index].PredictProba(features);
      if (!next) {
        return std::unexpected(next.error());
      }
      for (std::size_t row = 0; row < features.rows(); ++row) {
        for (std::size_t cls = 0; cls < class_count_; ++cls) {
          probabilities[row][cls] += (*next)[row][cls];
        }
      }
    }
    for (std::size_t row = 0; row < features.rows(); ++row) {
      for (std::size_t cls = 0; cls < class_count_; ++cls) {
        probabilities[row][cls] /= static_cast<double>(estimators_.size());
      }
    }
    return probabilities;
  }

  std::vector<int> classes() const { return MakeClassLabels(class_count_); }

  EstimatorSpec spec() const { return spec_; }

  std::expected<std::string, std::string> SaveState() const {
    return std::format("{}\n{}", class_count_, spec_.use_proba ? 1 : 0) +
           SaveModelStates(estimators_);
  }

  std::expected<void, std::string> LoadState(std::string_view state) {
    StateReader reader(state);
    return reader.ReadLine("invalid voting classifier class count")
        .and_then([](std::string_view line) {
          return ParseNumber<std::size_t>(line,
                                          "voting classifier class count");
        })
        .and_then([this, &reader](std::size_t class_count)
                      -> std::expected<void, std::string> {
          class_count_ = class_count;
          return reader.ReadLine("invalid voting classifier mode")
              .and_then([this](std::string_view line)
                            -> std::expected<void, std::string> {
                if (line == "1") {
                  spec_.use_proba = true;
                } else if (line != "0") {
                  return std::unexpected("invalid voting classifier mode");
                }
                return std::expected<void, std::string>{};
              });
        })
        .and_then([this, &reader]() -> std::expected<void, std::string> {
          auto models = MakeBaseClassifiers(spec_.estimators, class_count_);
          if (!models) {
            return std::unexpected(models.error());
          }
          estimators_ = std::move(*models);
          return LoadModelStates(reader, estimators_, "classifier");
        });
  }

private:
  VotingClassifierSpec spec_;
  std::size_t class_count_;
  std::vector<Classifier> estimators_;
};

class StackingRegressorModel {
public:
  explicit StackingRegressorModel(StackingRegressorSpec spec) : spec_(spec) {}

  std::string_view name() const { return "stacking_regressor"; }

  std::expected<void, std::string> Fit(const DenseMatrix &features,
                                       std::span<const double> targets) {
    auto base_models = MakeBaseRegressors(spec_.estimators);
    if (!base_models) {
      return std::unexpected(base_models.error());
    }
    auto final_model = MakeBaseRegressor(spec_.final_estimator);
    if (!final_model) {
      return std::unexpected(final_model.error());
    }
    auto folds =
        ml::MakeKFoldIndices(features.rows(), spec_.cv_folds, spec_.seed);
    if (!folds) {
      return std::unexpected(folds.error());
    }

    DenseMatrix meta(features.rows(), spec_.estimators.size(), 0.0);
    estimators_.clear();
    estimators_.reserve(spec_.estimators.size());

    for (std::size_t estimator_index = 0;
         estimator_index < spec_.estimators.size(); ++estimator_index) {
      for (const auto &fold : *folds) {
        auto model = MakeBaseRegressor(spec_.estimators[estimator_index]);
        if (!model) {
          return std::unexpected(model.error());
        }
        const DenseMatrix train_features = features.SliceRows(fold.train);
        const Vector train_targets = SelectByIndices(targets, fold.train);
        if (auto status = (*model).Fit(train_features, train_targets);
            !status) {
          return std::unexpected(status.error());
        }
        const DenseMatrix test_features = features.SliceRows(fold.test);
        auto predictions = (*model).Predict(test_features);
        if (!predictions) {
          return std::unexpected(predictions.error());
        }
        for (std::size_t row = 0; row < fold.test.size(); ++row) {
          meta[fold.test[row]][estimator_index] = (*predictions)[row];
        }
      }

      auto fitted = MakeBaseRegressor(spec_.estimators[estimator_index]);
      if (!fitted) {
        return std::unexpected(fitted.error());
      }
      if (auto status = (*fitted).Fit(features, targets); !status) {
        return std::unexpected(status.error());
      }
      estimators_.push_back(std::move(*fitted));
    }

    final_estimator_ = std::move(*final_model);
    std::vector<double> meta_targets(targets.begin(), targets.end());
    return final_estimator_->Fit(meta, meta_targets);
  }

  std::expected<Vector, std::string>
  Predict(const DenseMatrix &features) const {
    if (!final_estimator_ || estimators_.empty()) {
      return std::unexpected("stacking regressor is not fitted");
    }
    DenseMatrix meta(features.rows(), estimators_.size(), 0.0);
    for (std::size_t estimator_index = 0; estimator_index < estimators_.size();
         ++estimator_index) {
      auto predictions = estimators_[estimator_index].Predict(features);
      if (!predictions) {
        return std::unexpected(predictions.error());
      }
      for (std::size_t row = 0; row < features.rows(); ++row) {
        meta[row][estimator_index] = (*predictions)[row];
      }
    }
    return final_estimator_->Predict(meta);
  }

  EstimatorSpec spec() const { return spec_; }

  std::expected<std::string, std::string> SaveState() const {
    return SaveModelStates(estimators_) +
           SaveModelStateChunk(*final_estimator_);
  }

  std::expected<void, std::string> LoadState(std::string_view state) {
    auto base_models = MakeBaseRegressors(spec_.estimators);
    if (!base_models) {
      return std::unexpected(base_models.error());
    }
    auto final_model = MakeBaseRegressor(spec_.final_estimator);
    if (!final_model) {
      return std::unexpected(final_model.error());
    }
    estimators_ = std::move(*base_models);
    final_estimator_ = std::move(*final_model);
    StateReader reader(state);
    return LoadModelStates(reader, estimators_, "regressor").and_then([&] {
      return LoadModelStateChunk(reader, *final_estimator_,
                                 "invalid stacking regressor final state size",
                                 "stacking regressor final state size",
                                 "invalid stacking regressor final state");
    });
  }

private:
  StackingRegressorSpec spec_;
  std::vector<Regressor> estimators_;
  std::optional<Regressor> final_estimator_;
};

class StackingClassifierModel {
public:
  StackingClassifierModel(StackingClassifierSpec spec, std::size_t class_count)
      : spec_(spec), class_count_(class_count) {}

  std::string_view name() const { return "stacking_classifier"; }

  std::expected<void, std::string> Fit(const DenseMatrix &features,
                                       std::span<const int> labels) {
    auto base_models = MakeBaseClassifiers(spec_.estimators, class_count_);
    if (!base_models) {
      return std::unexpected(base_models.error());
    }
    auto final_model = MakeBaseClassifier(spec_.final_estimator, class_count_);
    if (!final_model) {
      return std::unexpected(final_model.error());
    }
    auto folds =
        ml::MakeStratifiedFoldIndices(labels, spec_.cv_folds, spec_.seed);
    if (!folds) {
      return std::unexpected(folds.error());
    }

    const std::size_t meta_cols = spec_.estimators.size() * class_count_;
    DenseMatrix meta(features.rows(), meta_cols, 0.0);
    estimators_.clear();
    estimators_.reserve(spec_.estimators.size());

    for (std::size_t estimator_index = 0;
         estimator_index < spec_.estimators.size(); ++estimator_index) {
      for (const auto &fold : *folds) {
        auto model =
            MakeBaseClassifier(spec_.estimators[estimator_index], class_count_);
        if (!model) {
          return std::unexpected(model.error());
        }
        const DenseMatrix train_features = features.SliceRows(fold.train);
        const LabelVector train_labels = SelectByIndices(labels, fold.train);
        if (auto status = (*model).Fit(train_features, train_labels); !status) {
          return std::unexpected(status.error());
        }
        const DenseMatrix test_features = features.SliceRows(fold.test);
        auto probabilities = (*model).PredictProba(test_features);
        if (!probabilities) {
          return std::unexpected(probabilities.error());
        }
        for (std::size_t row = 0; row < fold.test.size(); ++row) {
          const std::size_t sample = fold.test[row];
          for (std::size_t cls = 0; cls < class_count_; ++cls) {
            meta[sample][(estimator_index * class_count_) + cls] =
                (*probabilities)[row][cls];
          }
        }
      }

      auto fitted =
          MakeBaseClassifier(spec_.estimators[estimator_index], class_count_);
      if (!fitted) {
        return std::unexpected(fitted.error());
      }
      if (auto status = (*fitted).Fit(features, labels); !status) {
        return std::unexpected(status.error());
      }
      estimators_.push_back(std::move(*fitted));
    }

    final_estimator_ = std::move(*final_model);
    return final_estimator_->Fit(meta, labels);
  }

  std::expected<LabelVector, std::string>
  Predict(const DenseMatrix &features) const {
    return PredictArgMax(PredictProba(features));
  }

  std::expected<DenseMatrix, std::string>
  PredictProba(const DenseMatrix &features) const {
    if (!final_estimator_ || estimators_.empty()) {
      return std::unexpected("stacking classifier is not fitted");
    }
    DenseMatrix meta(features.rows(), estimators_.size() * class_count_, 0.0);
    for (std::size_t estimator_index = 0; estimator_index < estimators_.size();
         ++estimator_index) {
      auto probabilities = estimators_[estimator_index].PredictProba(features);
      if (!probabilities) {
        return std::unexpected(probabilities.error());
      }
      for (std::size_t row = 0; row < features.rows(); ++row) {
        for (std::size_t cls = 0; cls < class_count_; ++cls) {
          meta[row][(estimator_index * class_count_) + cls] =
              (*probabilities)[row][cls];
        }
      }
    }
    return final_estimator_->PredictProba(meta);
  }

  std::vector<int> classes() const { return MakeClassLabels(class_count_); }

  EstimatorSpec spec() const { return spec_; }

  std::expected<std::string, std::string> SaveState() const {
    return std::format("{}\n", class_count_) + SaveModelStates(estimators_) +
           SaveModelStateChunk(*final_estimator_);
  }

  std::expected<void, std::string> LoadState(std::string_view state) {
    StateReader reader(state);
    return reader.ReadLine("invalid stacking classifier class count")
        .and_then([](std::string_view line) {
          return ParseNumber<std::size_t>(line,
                                          "stacking classifier class count");
        })
        .and_then([this, &reader](std::size_t class_count)
                      -> std::expected<void, std::string> {
          class_count_ = class_count;
          auto base_models =
              MakeBaseClassifiers(spec_.estimators, class_count_);
          if (!base_models) {
            return std::unexpected(base_models.error());
          }
          auto final_model =
              MakeBaseClassifier(spec_.final_estimator, class_count_);
          if (!final_model) {
            return std::unexpected(final_model.error());
          }
          estimators_ = std::move(*base_models);
          final_estimator_ = std::move(*final_model);
          return LoadModelStates(reader, estimators_, "classifier");
        })
        .and_then([&] {
          return LoadModelStateChunk(
              reader, *final_estimator_,
              "invalid stacking classifier final state size",
              "stacking classifier final state size",
              "invalid stacking classifier final state");
        });
  }

private:
  StackingClassifierSpec spec_;
  std::size_t class_count_;
  std::vector<Classifier> estimators_;
  std::optional<Classifier> final_estimator_;
};

std::expected<Regressor, std::string>
MakeVotingRegressorModel(const VotingRegressorSpec &spec) {
  if (spec.estimators.empty()) {
    return std::unexpected(
        "voting regressor requires at least one base estimator");
  }
  return Regressor(VotingRegressorModel(spec));
}

std::expected<Regressor, std::string>
MakeStackingRegressorModel(const StackingRegressorSpec &spec) {
  if (spec.estimators.empty()) {
    return std::unexpected(
        "stacking regressor requires at least one base estimator");
  }
  if (spec.cv_folds < 2) {
    return std::unexpected("stacking regressor requires cv_folds >= 2");
  }
  return Regressor(StackingRegressorModel(spec));
}

std::expected<Classifier, std::string>
MakeVotingClassifierModel(const VotingClassifierSpec &spec,
                          std::size_t class_count) {
  if (spec.estimators.empty()) {
    return std::unexpected(
        "voting classifier requires at least one base estimator");
  }
  return Classifier(VotingClassifierModel(spec, class_count));
}

std::expected<Classifier, std::string>
MakeStackingClassifierModel(const StackingClassifierSpec &spec,
                            std::size_t class_count) {
  if (spec.estimators.empty()) {
    return std::unexpected(
        "stacking classifier requires at least one base estimator");
  }
  if (spec.cv_folds < 2) {
    return std::unexpected("stacking classifier requires cv_folds >= 2");
  }
  return Classifier(StackingClassifierModel(spec, class_count));
}

}
