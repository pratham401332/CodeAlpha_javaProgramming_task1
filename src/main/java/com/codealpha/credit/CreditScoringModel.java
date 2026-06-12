package com.codealpha.credit;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Random;

public class CreditScoringModel {
    public static void main(String[] args) throws IOException {
        Path datasetPath = Path.of(args.length > 0 ? args[0] : "data/credit_data.csv");
        List<Example> allExamples = loadData(datasetPath);

        if (allExamples.isEmpty()) {
            System.err.println("No training data loaded. Please verify the CSV file path.");
            return;
        }

        Collections.shuffle(allExamples, new Random(42));
        int splitIndex = (int) (allExamples.size() * 0.75);
        List<Example> trainExamples = new ArrayList<>(allExamples.subList(0, splitIndex));
        List<Example> testExamples = new ArrayList<>(allExamples.subList(splitIndex, allExamples.size()));

        FeatureScaler scaler = new FeatureScaler();
        scaler.fit(trainExamples);
        scaler.transform(trainExamples);
        scaler.transform(testExamples);

        LogisticRegression model = new LogisticRegression(0.2, 15000, 1e-6);
        model.fit(trainExamples);

        System.out.println("=== Model performance ===");
        evaluate(model, trainExamples, "Training");
        evaluate(model, testExamples, "Test");
    }

    private static List<Example> loadData(Path path) throws IOException {
        List<Example> examples = new ArrayList<>();

        try (BufferedReader reader = Files.newBufferedReader(path)) {
            String header = reader.readLine();
            if (header == null) {
                return examples;
            }

            String line;
            while ((line = reader.readLine()) != null) {
                String[] tokens = line.split(",");
                if (tokens.length < 6) {
                    continue;
                }

                double income = Double.parseDouble(tokens[0].trim());
                double debts = Double.parseDouble(tokens[1].trim());
                double paymentHistory = Double.parseDouble(tokens[2].trim());
                double creditUtilization = Double.parseDouble(tokens[3].trim());
                double missedPayments = Double.parseDouble(tokens[4].trim());
                int label = Integer.parseInt(tokens[5].trim());

                Example example = new Example();
                example.income = income;
                example.debts = debts;
                example.paymentHistory = paymentHistory;
                example.creditUtilization = creditUtilization;
                example.missedPayments = missedPayments;
                example.label = label;
                example.features = new double[] {
                        income,
                        debts,
                        paymentHistory,
                        creditUtilization,
                        missedPayments,
                        debts / Math.max(1.0, income),
                        paymentHistory / 10.0
                };

                examples.add(example);
            }
        }

        return examples;
    }

    private static void evaluate(LogisticRegression model, List<Example> examples, String name) {
        int tp = 0, tn = 0, fp = 0, fn = 0;
        List<ScoredExample> scored = new ArrayList<>();

        for (Example example : examples) {
            double score = model.predictProbability(example.features);
            int predicted = score >= 0.50 ? 1 : 0;
            if (predicted == 1 && example.label == 1)
                tp++;
            if (predicted == 0 && example.label == 0)
                tn++;
            if (predicted == 1 && example.label == 0)
                fp++;
            if (predicted == 0 && example.label == 1)
                fn++;
            scored.add(new ScoredExample(score, example.label));
        }

        double accuracy = (double) (tp + tn) / examples.size();
        double precision = tp + fp == 0 ? 0.0 : (double) tp / (tp + fp);
        double recall = tp + fn == 0 ? 0.0 : (double) tp / (tp + fn);
        double f1 = precision + recall == 0 ? 0.0 : 2.0 * precision * recall / (precision + recall);
        double rocAuc = computeRocAuc(scored);

        System.out.println("--- " + name + " set ---");
        System.out.printf("Accuracy : %.3f%n", accuracy);
        System.out.printf("Precision: %.3f%n", precision);
        System.out.printf("Recall   : %.3f%n", recall);
        System.out.printf("F1 score : %.3f%n", f1);
        System.out.printf("ROC-AUC  : %.3f%n", rocAuc);
        System.out.printf("TP=%d TN=%d FP=%d FN=%d%n", tp, tn, fp, fn);
    }

    private static double computeRocAuc(List<ScoredExample> scoredExamples) {
        scoredExamples.sort(Comparator.comparingDouble((ScoredExample e) -> e.score).reversed());
        int positives = 0;
        int negatives = 0;
        for (ScoredExample score : scoredExamples) {
            if (score.label == 1)
                positives++;
            else
                negatives++;
        }
        if (positives == 0 || negatives == 0) {
            return 0.5;
        }

        double negativesAfter = 0.0;
        double positiveNegativePairs = 0.0;
        for (int i = scoredExamples.size() - 1; i >= 0; i--) {
            ScoredExample example = scoredExamples.get(i);
            if (example.label == 0) {
                negativesAfter += 1.0;
            } else {
                positiveNegativePairs += negativesAfter;
            }
        }

        return positiveNegativePairs / (positives * negatives);
    }

    private static class Example {
        double income;
        double debts;
        double paymentHistory;
        double creditUtilization;
        double missedPayments;
        int label;
        double[] features;
    }

    private static class ScoredExample {
        final double score;
        final int label;

        ScoredExample(double score, int label) {
            this.score = score;
            this.label = label;
        }
    }

    private static class FeatureScaler {
        private double[] means;
        private double[] stds;

        void fit(List<Example> examples) {
            int n = examples.get(0).features.length;
            means = new double[n];
            stds = new double[n];

            for (Example example : examples) {
                for (int i = 0; i < n; i++) {
                    means[i] += example.features[i];
                }
            }
            for (int i = 0; i < n; i++) {
                means[i] /= examples.size();
            }
            for (Example example : examples) {
                for (int i = 0; i < n; i++) {
                    double diff = example.features[i] - means[i];
                    stds[i] += diff * diff;
                }
            }
            for (int i = 0; i < n; i++) {
                stds[i] = Math.sqrt(stds[i] / examples.size());
                if (stds[i] < 1e-8) {
                    stds[i] = 1.0;
                }
            }
        }

        void transform(List<Example> examples) {
            for (Example example : examples) {
                for (int i = 0; i < example.features.length; i++) {
                    example.features[i] = (example.features[i] - means[i]) / stds[i];
                }
            }
        }
    }

    private static class LogisticRegression {
        private final double learningRate;
        private final int maxIterations;
        private final double tolerance;
        private double[] weights;
        private double bias;

        LogisticRegression(double learningRate, int maxIterations, double tolerance) {
            this.learningRate = learningRate;
            this.maxIterations = maxIterations;
            this.tolerance = tolerance;
        }

        void fit(List<Example> examples) {
            int nFeatures = examples.get(0).features.length;
            weights = new double[nFeatures];
            bias = 0.0;

            for (int iteration = 0; iteration < maxIterations; iteration++) {
                double[] gradient = new double[nFeatures];
                double biasGradient = 0.0;
                double loss = 0.0;
                for (Example example : examples) {
                    double z = bias;
                    for (int j = 0; j < nFeatures; j++) {
                        z += weights[j] * example.features[j];
                    }
                    double prediction = sigmoid(z);
                    double error = prediction - example.label;
                    loss += -example.label * Math.log(prediction + 1e-15)
                            - (1 - example.label) * Math.log(1 - prediction + 1e-15);
                    biasGradient += error;
                    for (int j = 0; j < nFeatures; j++) {
                        gradient[j] += error * example.features[j];
                    }
                }

                for (int j = 0; j < nFeatures; j++) {
                    weights[j] -= learningRate * gradient[j] / examples.size();
                }
                bias -= learningRate * biasGradient / examples.size();

                double averageLoss = loss / examples.size();
                if (averageLoss < tolerance) {
                    break;
                }
            }
        }

        double predictProbability(double[] features) {
            double z = bias;
            for (int j = 0; j < weights.length; j++) {
                z += weights[j] * features[j];
            }
            return sigmoid(z);
        }

        private static double sigmoid(double z) {
            return 1.0 / (1.0 + Math.exp(-z));
        }
    }
}
