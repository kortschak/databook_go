//go:generate bash -c "rm -f CH07_SEC03_SINDY_Lorenz*.png"
//go:generate gd -o CH07_SEC03_SINDY_Lorenz.md CH07_SEC03_SINDY_Lorenz.go

package main

import (
	"cmp"
	"fmt"
	"log"
	"math"
	"slices"
	"strings"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
)

func main() {
	// Simulate the Lorenz System
	const (
		dt    = 0.01
		steps = 5000
		beta  = 8.0 / 3
		sigma = 10
		rho   = 28
	)

	t := floats.Span(make([]float64, steps), dt, steps*dt)
	lorenzDeriv := func(dst, y []float64) {
		dst[0] = sigma * (y[1] - y[0])
		dst[1] = y[0]*(rho-y[2]) - y[1]
		dst[2] = y[0]*y[1] - beta*y[2]
	}
	x0 := []float64{-8, 8, 27}

	/*{md}
	Gonum does not provide an ODE solver, so the `odeint` function in the helper code
	below stands in for SciPy's.
	*/

	x := odeint(lorenzDeriv, x0, t, 1e-12)

	// Compute Derivative
	dx := mat.NewDense(len(t), 3, nil)
	for i := range t {
		lorenzDeriv(dx.RawRowView(i), x.RawRowView(i))
	}

	theta, terms := poolData(x, []string{"x", "y", "z"}, 3) // Up to third order polynomials
	const lambda = 0.025                                    // sparsification knob lambda
	xi := sparsifyDynamics(theta, dx, lambda)

	fmt.Print(coefficientTable(terms, xi))

	/*{md}
	The only terms left are those of the Lorenz system, with their coefficients. The
	derivatives here are calculated from the equations. They would have to be estimated
	if there were only measurements of the variables.
	*/
}

/*{md}
The code below is helper code only.
*/

// odeint returns the solution to dy/dt = rhs(y) with a row for each of the times
// in t, starting from y0 at t[0]. The rhs function must write the derivative of y
// into dst and must not modify y. Steps are taken using the Dormand-Prince 5(4)
// method with the step size chosen to keep the estimated error of each element of
// y within tol, relative to the greater of one and its magnitude.
func odeint(rhs func(dst, y []float64), y0, t []float64, tol float64) *mat.Dense {
	k := make([][]float64, len(dormandPrince))
	for i := range k {
		k[i] = make([]float64, len(y0))
	}
	y := slices.Clone(y0)
	next := make([]float64, len(y0))
	errs := make([]float64, len(y0))

	sol := mat.NewDense(len(t), len(y0), nil)
	sol.SetRow(0, y0)
	h := (t[1] - t[0]) / 100
	for i, end := range t[1:] {
		for now := t[i]; now < end; {
			// Do not step past the requested time.
			step := math.Min(h, end-now)
			if now+step == now {
				log.Fatalf("step size too small at t=%v", now)
			}

			// The final stage is evaluated at the fifth order solution
			// so next holds that solution at the end of the loop.
			for s, row := range dormandPrince {
				copy(next, y)
				for j, a := range row {
					floats.AddScaled(next, step*a, k[j])
				}
				rhs(k[s], next)
			}
			clear(errs)
			for s, e := range dormandPrinceErr {
				floats.AddScaled(errs, step*e, k[s])
			}

			var worst float64
			for j, e := range errs {
				scale := tol * math.Max(1, math.Abs(y[j]))
				worst = math.Max(worst, math.Abs(e)/scale)
			}
			if math.IsNaN(worst) {
				log.Fatalf("solution diverged at t=%v", now)
			}
			if worst <= 1 {
				y, next = next, y
				if step == end-now {
					now = end
				} else {
					now += step
				}
			}
			if worst > 1 || step == h {
				h = step * math.Min(5, math.Max(0.2, 0.9*math.Pow(worst, -0.2)))
			}
		}
		sol.SetRow(i+1, y)
	}
	return sol
}

// dormandPrince holds the stage coefficients of the Dormand-Prince method.
var dormandPrince = [][]float64{
	{},
	{1.0 / 5},
	{3.0 / 40, 9.0 / 40},
	{44.0 / 45, -56.0 / 15, 32.0 / 9},
	{19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729},
	{9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656},
	{35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84},
}

// dormandPrinceErr holds the differences between the weights of the fifth and
// fourth order solutions.
var dormandPrinceErr = []float64{
	71.0 / 57600, 0, -71.0 / 16695, 71.0 / 1920, -17253.0 / 339200, 22.0 / 525, -1.0 / 40,
}

// poolData returns a matrix with a column for each product of up to order of the
// columns of x, starting with a column of ones for the empty product. The names of
// the columns of x are used to make names for the products.
func poolData(x *mat.Dense, names []string, order int) (theta *mat.Dense, terms []string) {
	rows, vars := x.Dims()

	// Each term is the indexes of the columns to multiply, in ascending order.
	products := [][]int{{}}
	last := products
	for range order {
		var next [][]int
		for _, p := range last {
			first := 0
			if len(p) != 0 {
				first = p[len(p)-1]
			}
			for j := first; j < vars; j++ {
				next = append(next, append(slices.Clone(p), j))
			}
		}
		products = append(products, next...)
		last = next
	}

	theta = mat.NewDense(rows, len(products), nil)
	theta.Apply(func(i, j int, _ float64) float64 {
		v := 1.0
		for _, k := range products[j] {
			v *= x.At(i, k)
		}
		return v
	}, theta)
	for _, p := range products {
		term := ""
		for _, k := range p {
			term += names[k]
		}
		terms = append(terms, cmp.Or(term, "1"))
	}
	return theta, terms
}

// sparsifyDynamics returns sparse coefficients xi for which theta*xi is close to
// dxdt, found by sequentially thresholded least squares. Coefficients smaller in
// magnitude than lambda are removed before each of ten regressions.
func sparsifyDynamics(theta, dxdt *mat.Dense, lambda float64) *mat.Dense {
	rows, terms := theta.Dims()
	_, n := dxdt.Dims()
	var xi mat.Dense
	err := xi.Solve(theta, dxdt) // Initial guess: Least-squares
	if err != nil {
		log.Fatal(err)
	}
	for range 10 {
		for j := range n {
			// Find the large coefficients.
			var big []int
			for i := range terms {
				if math.Abs(xi.At(i, j)) >= lambda {
					big = append(big, i)
				}
				xi.Set(i, j, 0)
			}
			if len(big) == 0 {
				continue
			}

			// Regress dynamics onto remaining terms to find sparse xi.
			remaining := mat.NewDense(rows, len(big), nil)
			for k, i := range big {
				remaining.SetCol(k, mat.Col(nil, i, theta))
			}
			var coeffs mat.VecDense
			err := coeffs.SolveVec(remaining, dxdt.ColView(j))
			if err != nil {
				log.Fatal(err)
			}
			for k, i := range big {
				xi.Set(i, j, coeffs.AtVec(k))
			}
		}
	}
	return &xi
}

// coefficientTable returns a table of the coefficients of each of the terms in the
// derivative of each variable.
func coefficientTable(terms []string, xi *mat.Dense) string {
	var buf strings.Builder
	fmt.Fprintf(&buf, "%4s %12s %12s %12s\n", "", "dx/dt", "dy/dt", "dz/dt")
	for i, term := range terms {
		fmt.Fprintf(&buf, "%4s %12.8f %12.8f %12.8f\n", term, xi.At(i, 0), xi.At(i, 1), xi.At(i, 2))
	}
	return buf.String()
}
