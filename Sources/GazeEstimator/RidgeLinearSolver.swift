import Foundation

/// Errors thrown by the pure-Swift linear solver and gaze models.
public enum GazeEstimationError: Error, Sendable, Equatable {
    case insufficientCalibrationSamples(required: Int, actual: Int)
    case notCalibrated
    case singularMatrix
    case invalidDimensions(String)
}

/// Pure-Swift dense linear algebra routines with zero external dependencies.
public enum RidgeLinearSolver: Sendable {
    /// Solves the linear system A * x = b using Gaussian elimination with partial pivoting.
    public static func solve(matrix a: [[Double]], rhs b: [Double]) throws -> [Double] {
        let n = a.count
        guard n > 0, b.count == n else {
            throw GazeEstimationError.invalidDimensions("Matrix and RHS dimensions must match and be non-empty.")
        }
        for row in a {
            guard row.count == n else {
                throw GazeEstimationError.invalidDimensions("Matrix must be square.")
            }
        }

        // Build augmented matrix [A | b]
        var aug = Array(repeating: Array(repeating: 0.0, count: n + 1), count: n)
        for i in 0..<n {
            for j in 0..<n {
                aug[i][j] = a[i][j]
            }
            aug[i][n] = b[i]
        }

        // Forward elimination with partial pivoting
        for col in 0..<n {
            var pivotRow = col
            var maxAbs = abs(aug[col][col])
            for row in (col + 1)..<n {
                let candidate = abs(aug[row][col])
                if candidate > maxAbs {
                    maxAbs = candidate
                    pivotRow = row
                }
            }

            if maxAbs < 1e-12 || !maxAbs.isFinite {
                throw GazeEstimationError.singularMatrix
            }

            if pivotRow != col {
                aug.swapAt(col, pivotRow)
            }

            let pivot = aug[col][col]
            for row in (col + 1)..<n {
                let factor = aug[row][col] / pivot
                if factor == 0 { continue }
                aug[row][col] = 0.0
                for k in (col + 1)...n {
                    aug[row][k] -= factor * aug[col][k]
                }
            }
        }

        // Back substitution
        var x = Array(repeating: 0.0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = aug[i][n]
            for j in (i + 1)..<n {
                sum -= aug[i][j] * x[j]
            }
            let diag = aug[i][i]
            if abs(diag) < 1e-12 || !diag.isFinite {
                throw GazeEstimationError.singularMatrix
            }
            x[i] = sum / diag
        }
        return x
    }

    /// Fits Ridge-regularized linear regression weights `w` minimizing ||Xw - y||^2 + lambda ||D w||^2.
    ///
    /// When `regularizeFirstFeature` is `false` (default), index 0 is treated as an unpenalized intercept.
    public static func fitRidge(
        designMatrix x: [[Double]],
        targets y: [Double],
        lambda: Double,
        regularizeFirstFeature: Bool = false
    ) throws -> [Double] {
        let sampleCount = x.count
        guard sampleCount > 0, y.count == sampleCount else {
            throw GazeEstimationError.invalidDimensions("Design matrix rows must match target count.")
        }
        let featureCount = x[0].count
        guard featureCount > 0 else {
            throw GazeEstimationError.invalidDimensions("Feature vectors must be non-empty.")
        }
        for row in x {
            guard row.count == featureCount else {
                throw GazeEstimationError.invalidDimensions("Inconsistent feature vector length.")
            }
        }

        // Compute X^T X and X^T y
        var xtx = Array(repeating: Array(repeating: 0.0, count: featureCount), count: featureCount)
        var xty = Array(repeating: 0.0, count: featureCount)

        for s in 0..<sampleCount {
            let row = x[s]
            let target = y[s]
            for i in 0..<featureCount {
                let xi = row[i]
                xty[i] += xi * target
                for j in i..<featureCount {
                    xtx[i][j] += xi * row[j]
                }
            }
        }

        // Symmetrize and add Ridge penalty on diagonal
        let effectiveLambda = max(lambda, 0.0)
        for i in 0..<featureCount {
            for j in 0..<i {
                xtx[i][j] = xtx[j][i]
            }
            if i > 0 || regularizeFirstFeature {
                xtx[i][i] += effectiveLambda
            } else {
                // Tiny numerical jitter on intercept only to guard degenerate all-zero inputs
                xtx[i][i] += 1e-10
            }
        }

        return try solve(matrix: xtx, rhs: xty)
    }
}

/// Fitted 2D Ridge regressor with internal feature standardization for numerical stability.
public struct RidgeRegressor2D: Codable, Sendable, Equatable {
    public var lambda: Double
    public var featureMeans: [Double]
    public var featureScales: [Double]
    public var weightsX: [Double]
    public var weightsY: [Double]

    public init(lambda: Double = 0.05) {
        self.lambda = lambda
        self.featureMeans = []
        self.featureScales = []
        self.weightsX = []
        self.weightsY = []
    }

    public var isFitted: Bool {
        !weightsX.isEmpty && weightsX.count == weightsY.count
    }

    /// Fits two independent Ridge models (for screen x and y) from raw feature vectors.
    /// Do NOT include a constant intercept column in `rawFeatures`; one is prepended automatically.
    public mutating func fit(rawFeatures: [[Double]], targetsX: [Double], targetsY: [Double]) throws {
        let n = rawFeatures.count
        guard n >= 3 else {
            throw GazeEstimationError.insufficientCalibrationSamples(required: 3, actual: n)
        }
        guard targetsX.count == n, targetsY.count == n else {
            throw GazeEstimationError.invalidDimensions("Target arrays must match sample count.")
        }
        let d = rawFeatures[0].count
        guard d > 0 else {
            throw GazeEstimationError.invalidDimensions("Feature vectors must be non-empty.")
        }

        var means = Array(repeating: 0.0, count: d)
        for row in rawFeatures {
            guard row.count == d else {
                throw GazeEstimationError.invalidDimensions("Inconsistent feature dimensions.")
            }
            for j in 0..<d {
                means[j] += row[j]
            }
        }
        for j in 0..<d {
            means[j] /= Double(n)
        }

        var scales = Array(repeating: 0.0, count: d)
        for row in rawFeatures {
            for j in 0..<d {
                let diff = row[j] - means[j]
                scales[j] += diff * diff
            }
        }
        for j in 0..<d {
            let std = sqrt(scales[j] / Double(n))
            scales[j] = std > 1e-6 ? std : 1.0
        }

        var design: [[Double]] = []
        design.reserveCapacity(n)
        for row in rawFeatures {
            var standardized = Array(repeating: 1.0, count: d + 1)
            for j in 0..<d {
                standardized[j + 1] = (row[j] - means[j]) / scales[j]
            }
            design.append(standardized)
        }

        // Scale lambda with sample count so regularization strength stays consistent
        // whether calibrating with 9 samples or 135 samples.
        let scaledLambda = lambda * max(1.0, Double(n) / 10.0)
        let wx = try RidgeLinearSolver.fitRidge(designMatrix: design, targets: targetsX, lambda: scaledLambda, regularizeFirstFeature: false)
        let wy = try RidgeLinearSolver.fitRidge(designMatrix: design, targets: targetsY, lambda: scaledLambda, regularizeFirstFeature: false)

        self.featureMeans = means
        self.featureScales = scales
        self.weightsX = wx
        self.weightsY = wy
    }

    public func predict(rawFeature: [Double]) throws -> (x: Double, y: Double) {
        guard isFitted else {
            throw GazeEstimationError.notCalibrated
        }
        let d = featureMeans.count
        guard rawFeature.count == d else {
            throw GazeEstimationError.invalidDimensions("Expected \(d) features, got \(rawFeature.count).")
        }

        var px = weightsX[0]
        var py = weightsY[0]
        for j in 0..<d {
            let z = (rawFeature[j] - featureMeans[j]) / featureScales[j]
            px += weightsX[j + 1] * z
            py += weightsY[j + 1] * z
        }
        return (px, py)
    }
}
