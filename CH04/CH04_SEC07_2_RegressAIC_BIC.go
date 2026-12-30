//go:generate bash -c "rm -f CH04_SEC07_2_RegressAIC_BIC*.png"
//go:generate gd -o CH04_SEC07_2_RegressAIC_BIC.md CH04_SEC07_2_RegressAIC_BIC.go

package main

import (
	"fmt"
	"log"
	"math"
	"math/rand"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/optimize"
	"gonum.org/v1/gonum/stat"
	"gonum.org/v1/gonum/stat/distmv"
	"gonum.org/v1/gonum/stat/distuv"
)

func main() {
	/*{md}
	The Python code fits a model that has only a constant, twice, and does not fit a
	third model, so its AIC and BIC do not compare anything. This follows the book's
	MATLAB code instead. It simulates an autoregressive model with two lags,

	y[t] = -4 + 0.2 y[t-1] + 0.5 y[t-2] + noise

	where the noise has a variance of 2, and then fits models with one, two and
	three lags.
	*/

	const samples = 100
	y := simulate(rand.New(rand.NewSource(1)), samples, -4, []float64{0.2, 0.5}, 2)

	/*{md}
	Gonum does not provide time series models, so the parameters are found by
	maximizing the likelihood in the helper code below. The best model is the one
	with the lowest score. Both scores add a penalty for each parameter, which here
	are the constant, the lag coefficients and the variance.
	*/

	for lags := 1; lags <= 3; lags++ {
		constant, coef, variance, logL := fitAR(y, lags)
		k := float64(lags + 2) // number of parameters
		aic := 2*k - 2*logL
		bic := k*math.Log(samples) - 2*logL
		fmt.Printf("lags %d: AIC %.3f, BIC %.3f, log likelihood %.3f, constant %.3f, coefficients %.3f, variance %.3f\n",
			lags, aic, bic, logL, constant, coef, variance)
	}
}

/*{md}
The code below is helper code only.
*/

// simulate returns n values from an autoregressive model.
func simulate(rnd *rand.Rand, n int, constant float64, coef []float64, variance float64) []float64 {
	const discard = 1000 // Values to ignore while the effect of the start fades.
	y := make([]float64, discard+n)
	for t := range y {
		y[t] = constant + math.Sqrt(variance)*rnd.NormFloat64()
		for i, c := range coef {
			if t > i {
				y[t] += c * y[t-i-1]
			}
		}
	}
	return y[discard:]
}

// fitAR returns the parameters that maximize the likelihood of y for an
// autoregressive model with the given number of lags, and the logarithm of the
// likelihood.
func fitAR(y []float64, lags int) (constant float64, coef []float64, variance, logL float64) {
	// The parameters are the mean, the logarithm of the variance and the
	// coefficients. Start with a model that has no dependence on time.
	mean, v := stat.PopMeanVariance(y, nil)
	init := make([]float64, 2+lags)
	init[0], init[1] = mean, math.Log(v)
	problem := optimize.Problem{
		Func: func(p []float64) float64 { return -logLikelihood(y, p[0], math.Exp(p[1]), p[2:]) },
	}
	res, err := optimize.Minimize(problem, init, nil, &optimize.NelderMead{})
	if err != nil {
		log.Fatal(err)
	}
	coef = res.X[2:]
	return res.X[0] * (1 - floats.Sum(coef)), coef, math.Exp(res.X[1]), -res.F
}

// logLikelihood returns the logarithm of the likelihood of y for an
// autoregressive model with the given mean, noise variance and coefficients. It
// is negative infinity if the model is not stationary.
func logLikelihood(y []float64, mean, variance float64, coef []float64) float64 {
	// The first values have the stationary distribution of the model.
	lags := len(coef)
	cov, ok := autocovariance(variance, coef)
	if !ok {
		return math.Inf(-1)
	}
	sigma := mat.NewSymDense(lags, nil)
	mu := make([]float64, lags)
	for i := range mu {
		mu[i] = mean
		for j := i; j < lags; j++ {
			sigma.SetSym(i, j, cov[j-i])
		}
	}
	start, ok := distmv.NewNormal(mu, sigma, nil)
	if !ok {
		return math.Inf(-1)
	}
	logL := start.LogProb(y[:lags])

	// Each of the others depends on the values before it.
	noise := distuv.Normal{Mu: 0, Sigma: math.Sqrt(variance)}
	for t := lags; t < len(y); t++ {
		e := y[t] - mean
		for i, c := range coef {
			e -= c * (y[t-i-1] - mean)
		}
		logL += noise.LogProb(e)
	}
	return logL
}

// autocovariance returns the covariance of values that are up to len(coef) steps
// apart, found by solving the Yule-Walker equations. It returns false if there is
// no solution.
func autocovariance(variance float64, coef []float64) (cov []float64, ok bool) {
	n := len(coef) + 1
	a := mat.NewDense(n, n, nil)
	for i := 0; i < n; i++ {
		a.Set(i, i, 1)
	}
	for i := 0; i < n; i++ {
		for j, c := range coef {
			lag := max(i-j-1, j+1-i)
			a.Set(i, lag, a.At(i, lag)-c)
		}
	}
	b := mat.NewVecDense(n, nil)
	b.SetVec(0, variance)
	var x mat.VecDense
	err := x.SolveVec(a, b)
	return x.RawVector().Data, err == nil
}
