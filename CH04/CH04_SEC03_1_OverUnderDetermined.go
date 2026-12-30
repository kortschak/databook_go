//go:generate bash -c "rm -f CH04_SEC03_1_OverUnderDetermined*.png"
//go:generate gd -o CH04_SEC03_1_OverUnderDetermined.md CH04_SEC03_1_OverUnderDetermined.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/optimize/convex/lp"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/palette/moreland"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	rnd := rand.New(rand.NewSource(1))

	// Underdetermined
	n, m := 20, 100
	a := random(rnd, n, m)
	b := random(rnd, n, 1)

	/*{md}
	The Python code uses a general purpose optimizer to find both solutions. Here
	the solution with the smallest L2 norm is found directly, and the solution with
	the smallest L1 norm is found by solving a linear program with the simplex
	method. At most `n` elements of that solution are not zero.
	*/

	var x2 mat.Dense
	err := x2.Solve(a, b)
	if err != nil {
		log.Fatal(err)
	}
	v2 := mat.Col(nil, 0, &x2)
	v1 := minL1(a, mat.Col(nil, 0, b))

	img := vgimg.New(18*vg.Centimeter, 14*vg.Centimeter)
	drawTiles(draw.New(img), 2,
		barPlot("x2", v2, 1.5), barPlot("x1", v1, 1.5),
		histogram(v2, 40), histogram(v1, 40),
	)
	show.PNG(img.Image(), "", "")

	// Overdetermined
	n, m = 500, 100
	a = random(rnd, n, m)
	b = random(rnd, n, 1)

	/*{md}
	The norms are not smooth where elements of `x` are zero, but the general purpose
	optimizer used by the Python code needs a gradient, so it only gets near to the
	solution. Gonum does not provide a method for this kind of problem, so it is
	solved by the alternating direction method of multipliers in the helper code
	below. This gives elements that are exactly zero.
	*/

	var plots []*plot.Plot
	for _, lambda := range []float64{0, 0.1, 0.5} {
		x := mat.Col(nil, 0, regularized(a, b, lambda))
		fmt.Printf("lambda %.1f: %d of %d elements are not zero\n", lambda, floats.Count(isNonzero, x), m)
		h := histogram(x, 20)
		h.X.Min, h.X.Max = -0.15, 0.15
		plots = append(plots, barPlot(fmt.Sprintf("lambda = %.1f", lambda), x, 1.5), h)
	}
	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")

	// Matrix overdetermined system
	n, m = 300, 60
	p := 20
	a = random(rnd, n, m)
	b = random(rnd, n, p)

	/*{md}
	NumPy's `norm` treats a matrix differently from a vector, so the Python code
	minimizes the largest singular value of `A*X-B` with a penalty on the largest sum
	of magnitudes in a column of `X`. That penalty has no effect on columns with
	smaller sums. Here the norms are those of vectors holding all of the elements, as
	in the previous example, so all of them are penalized. The solution is not the
	same as in Python, but when `lambda` is zero it is the least-squares solution for
	both.
	*/

	img = vgimg.New(18*vg.Centimeter, 20*vg.Centimeter)
	tiles := draw.Tiles{Rows: 2, Cols: 1, PadY: 5 * vg.Millimeter}
	for i, lambda := range []float64{0, 0.1} {
		x := regularized(a, b, lambda)
		fmt.Printf("lambda %.1f: %d of %d elements are not zero\n", lambda, floats.Count(isNonzero, x.RawMatrix().Data), m*p)
		drawHeatMap(tiles.At(draw.New(img), 0, i), fmt.Sprintf("lambda = %.1f", lambda), x.T())
	}
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// random returns an r×c matrix with elements from zero to one.
func random(rnd *rand.Rand, r, c int) *mat.Dense {
	a := mat.NewDense(r, c, nil)
	a.Apply(func(_, _ int, _ float64) float64 { return rnd.Float64() }, a)
	return a
}

// minL1 returns the s with the smallest L1 norm that satisfies theta*s = y.
//
// The problem is solved as a linear program by writing s as the difference of
// two vectors with no negative elements and minimizing the sum of both.
func minL1(theta *mat.Dense, y []float64) []float64 {
	_, n := theta.Dims()
	var neg, a mat.Dense
	neg.Scale(-1, theta)
	a.Augment(theta, &neg)
	c := make([]float64, 2*n)
	floats.AddConst(1, c)
	_, parts, err := lp.Simplex(c, &a, y, 1e-10, nil)
	if err != nil {
		log.Fatal(err)
	}
	return floats.SubTo(make([]float64, n), parts[:n], parts[n:])
}

// drawTiles draws the plots in p to dc as a grid with the given number of
// columns.
func drawTiles(dc draw.Canvas, cols int, p ...*plot.Plot) {
	tiles := draw.Tiles{
		Rows: (len(p) + cols - 1) / cols, Cols: cols,
		PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter,
	}
	for i, p := range p {
		p.Draw(tiles.At(dc, i%cols, i/cols))
	}
}

var blue = color.RGBA{R: 31, G: 119, B: 180, A: 255}

// barPlot returns a plot of the values in v against their indices.
func barPlot(title string, v []float64, width vg.Length) *plot.Plot {
	bars, err := plotter.NewBarChart(plotter.Values(v), width)
	if err != nil {
		log.Fatal(err)
	}
	bars.Color = blue
	bars.LineStyle.Width = 0
	p := plot.New()
	p.Title.Text = title
	p.Add(bars)
	return p
}

// histogram returns a plot of the distribution of the values in v.
func histogram(v []float64, bins int) *plot.Plot {
	h, err := plotter.NewHist(plotter.Values(v), bins)
	if err != nil {
		log.Fatal(err)
	}
	h.FillColor = blue
	h.LineStyle.Width = 0
	p := plot.New()
	p.Add(h)
	return p
}

// regularized returns the x that minimizes
//
//	|a*x - b|₂ + lambda*|x|₁
//
// where the norms are those of vectors holding all of the elements.
//
// The solution is found by the alternating direction method of multipliers. This
// introduces r = a*x - b and z = x, so that each norm can be dealt with alone.
// See https://doi.org/10.1561/2200000016.
func regularized(a, b *mat.Dense, lambda float64) *mat.Dense {
	const (
		tol     = 1e-10
		maxIter = 10000
	)

	var x, r mat.Dense
	err := x.Solve(a, b)
	if err != nil {
		log.Fatal(err)
	}
	if lambda == 0 {
		return &x
	}
	r.Mul(a, &x)
	r.Sub(&r, b)

	// These set the sizes of the steps, but do not change the solution.
	_, m := a.Dims()
	rho := 1 / mat.Norm(&r, 2)
	weight := 0.1 * math.Pow(mat.Norm(a, 2), 2) / float64(m)

	var gram mat.SymDense
	gram.SymOuterK(1, a.T())
	for i := 0; i < m; i++ {
		gram.SetSym(i, i, gram.At(i, i)+weight)
	}
	var chol mat.Cholesky
	ok := chol.Factorize(&gram)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}

	// u and v are the Lagrange multipliers for r and z, divided by rho and
	// by rho*weight.
	rows, cols := b.Dims()
	u := mat.NewDense(rows, cols, nil)
	v := mat.NewDense(m, cols, nil)
	z := mat.DenseCopyOf(&x)
	for i := 0; i < maxIter; i++ {
		// Find x by least squares.
		var target, rhs, pull mat.Dense
		target.Add(b, &r)
		target.Sub(&target, u)
		rhs.Mul(a.T(), &target)
		pull.Sub(z, v)
		pull.Scale(weight, &pull)
		rhs.Add(&rhs, &pull)
		err := chol.SolveTo(&x, &rhs)
		if err != nil {
			log.Fatal(err)
		}

		// Move r towards zero as a whole.
		var resid mat.Dense
		resid.Mul(a, &x)
		resid.Sub(&resid, b)
		u.Add(u, &resid)
		r.Scale(math.Max(0, 1-1/(rho*mat.Norm(u, 2))), u)
		u.Sub(u, &r)

		// Move each element of z towards zero.
		prev := mat.DenseCopyOf(z)
		v.Add(v, &x)
		z.Apply(func(_, _ int, v float64) float64 { return shrink(v, lambda/(rho*weight)) }, v)
		v.Sub(v, z)

		limit := tol * mat.Norm(z, 2)
		converged := mat.EqualApprox(&resid, &r, tol*mat.Norm(b, 2)) &&
			mat.EqualApprox(&x, z, limit) &&
			mat.EqualApprox(prev, z, limit)
		if converged {
			return z
		}
	}
	log.Fatalf("no regularized solution found after %d iterations", maxIter)
	return nil
}

// shrink returns x moved towards zero by tau, stopping at zero.
func shrink(x, tau float64) float64 {
	if math.Abs(x) <= tau {
		return 0
	}
	return x - math.Copysign(tau, x)
}

func isNonzero(v float64) bool { return v != 0 }

// drawHeatMap draws the elements of a to dc, with a color bar.
func drawHeatMap(dc draw.Canvas, title string, a mat.Matrix) {
	colors := moreland.BlackBody()
	colors.SetMin(mat.Min(a))
	colors.SetMax(mat.Max(a))

	p := plot.New()
	p.Title.Text = title
	p.Add(plotter.NewHeatMap(grid{a}, colors.Palette(256)))
	bar := plot.New()
	bar.HideX()
	bar.Y.Padding = 0
	bar.Add(&plotter.ColorBar{ColorMap: colors, Vertical: true})

	const width = 2 * vg.Centimeter
	p.Draw(draw.Crop(dc, 0, -width, 0, 0))
	bar.Draw(draw.Crop(dc, dc.Max.X-dc.Min.X-width+5*vg.Millimeter, 0, 0, 0))
}

type grid struct {
	data mat.Matrix
}

func (g grid) Dims() (c, r int)   { r, c = g.data.Dims(); return c, r }
func (g grid) Z(c, r int) float64 { return g.data.At(r, c) }
func (g grid) X(c int) float64    { return float64(c) }
func (g grid) Y(r int) float64    { return float64(r) }
