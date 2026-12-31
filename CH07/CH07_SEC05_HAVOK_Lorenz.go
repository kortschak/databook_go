//go:generate bash -c "rm -f CH07_SEC05_HAVOK_Lorenz*.png"
//go:generate gd -o CH07_SEC05_HAVOK_Lorenz.md CH07_SEC05_HAVOK_Lorenz.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"slices"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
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

	t := floats.Span(make([]float64, steps+1), 0, steps*dt)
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

	// Eigen-time delay coordinates
	const (
		stackmax = 10 // Number of shift-stacked rows
		r        = 10 // rank of HAVOK model
	)
	h := mat.NewDense(stackmax, len(t)-stackmax, nil)
	h.Apply(func(i, j int, _ float64) float64 { return x.At(i+j, 0) }, h)
	var svd mat.SVD
	ok := svd.Factorize(h, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var v mat.Dense
	svd.VTo(&v)

	// Compute Derivatives (4th Order Central Difference)
	// The first and last two rows are lost in the derivative.
	rows, _ := v.Dims()
	dv := mat.NewDense(rows-4, r, nil)
	dv.Apply(func(i, j int, _ float64) float64 {
		return (-v.At(i+4, j) + 8*v.At(i+3, j) - 8*v.At(i+1, j) + v.At(i, j)) / (12 * dt)
	}, dv)
	trimmed := v.Slice(2, rows-2, 0, r)

	// Build HAVOK Regression Model on Time Delay Coordinates
	var xi mat.Dense
	err := xi.Solve(trimmed, dv)
	if err != nil {
		log.Fatal(err)
	}
	a := xi.Slice(0, r-1, 0, r-1).T()
	b := xi.Slice(r-1, r, 0, r-1).T()

	/*{md}
	The Python code ends here without showing its results. The model is
	dv/dt = Av + Bv₁₀, where v is the first nine time delay coordinates and the tenth
	is a forcing term.

	Most of the largest elements of A are next to its diagonal, with opposite signs on
	each side. The forcing is small most of the time. Its largest bursts are close to
	where v₁ changes sign, when the trajectory moves from one lobe of the attractor to
	the other, but some of the moves have no large burst.

	The Python code gives slightly different values for A and B, because the system is
	chaotic and the two solutions of its equations are not the same after t is about 20.
	The signs of the coordinates are also arbitrary, and they affect the signs in A and
	B.
	*/

	fmt.Printf("A =\n%.3f\n\n", mat.Formatted(a, mat.Squeeze()))
	fmt.Printf("B =\n%.3f\n", mat.Formatted(b, mat.Squeeze()))

	times := t[2 : rows-2]
	var plots []*plot.Plot
	for _, j := range []int{0, r - 1} {
		p := plot.New()
		p.X.Label.Text = "t"
		p.Y.Label.Text = fmt.Sprintf("v%d", j+1)
		p.Add(line(slicesToXYs(times, mat.Col(nil, j, trimmed)), mplBlue, 1))
		plots = append(plots, p)
	}
	img := vgimg.New(24*vg.Centimeter, 14*vg.Centimeter)
	drawAligned(draw.New(img), plots...)
	show.PNG(img.Image(), "", "")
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

func line(xy plotter.XYs, col color.Color, width vg.Length) *plotter.Line {
	l, err := plotter.NewLine(xy)
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	l.LineStyle.Width = width
	return l
}

func slicesToXYs(x, y []float64) plotter.XYs {
	if len(x) != len(y) {
		log.Fatalf("mismatched data lengths %d != %d", len(x), len(y))
	}
	xy := make(plotter.XYs, len(x))
	for i := range x {
		xy[i] = plotter.XY{X: x[i], Y: y[i]}
	}
	return xy
}

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}

// drawAligned draws the plots in p to dc in a column with their x-axes aligned.
func drawAligned(dc draw.Canvas, p ...*plot.Plot) {
	rows := make([][]*plot.Plot, len(p))
	for i, p := range p {
		rows[i] = []*plot.Plot{p}
	}
	tiles := draw.Tiles{Rows: len(p), Cols: 1, PadY: 5 * vg.Millimeter}
	for i, row := range plot.Align(rows, tiles, dc) {
		p[i].Draw(row[0])
	}
}
