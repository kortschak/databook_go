//go:generate bash -c "rm -f CH04_SEC04_1_CompareRegression*.png"
//go:generate gd -o CH04_SEC04_1_CompareRegression.md CH04_SEC04_1_CompareRegression.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"
	"slices"
	"sort"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/plotutil"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	const (
		n      = 100
		l      = 4
		m      = 20 // Number of polynomial terms
		trials = 100
	)
	rnd := rand.New(rand.NewSource(1))
	x := floats.Span(make([]float64, n), 0, l)
	f := floats.MulTo(make([]float64, n), x, x) // Parabola with 100 data points
	phi := vandermonde(x, m)                    // Build matrix A
	svd := factorize(phi)

	p := plot.New()
	p.Add(line(x, f, color.Black))
	c := vgimg.New(12*vg.Centimeter, 8*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")

	var plots []*plot.Plot
	for j := 0; j < 4; j++ {
		a := solveSVD(svd, noisy(rnd, f, 0.1), 1e-15) // Least-square fit
		plots = append(plots, barPlot("", a, 6))
	}
	img := vgimg.New(18*vg.Centimeter, 12*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")

	/*{md}
	The first two regressions differ in the singular values that they ignore. In
	NumPy, `pinv` ignores those smaller than 1e-15 of the largest, and `lstsq` those
	smaller than the precision of the numbers multiplied by the number of rows,
	which is about 2e-14.

	Gonum does not provide the others, so they are in the helper code below. They
	minimize the same functions as scikit-learn, but there are two differences from
	the Python code:

	- The columns of `phi` range in size over many orders of magnitude. This makes
	  scikit-learn's elastic net stop before it reaches the solution, with a warning,
	  and its Huber regression stop a long way from it. The methods used here find
	  the solution, so the coefficients are not the same.
	- The scikit-learn regressions fit an intercept, which the Python code leaves
	  out of its results. Here it is the coefficient of the constant column of `phi`.

	As a result, the errors of the elastic net and Huber regressions are smaller than
	they are in Python. The intercept of the ridge regression is close to zero, so
	leaving it out makes little difference.
	*/

	// Different regressions
	ratio := 0.1
	eps := math.Nextafter(1, 2) - 1
	methods := []struct {
		name string
		fit  func(f []float64) []float64
	}{
		{"pinv", func(f []float64) []float64 { return solveSVD(svd, f, 1e-15) }},
		{"lstsq", func(f []float64) []float64 { return solveSVD(svd, f, n*eps) }},
		{"elastic (alpha=1)", func(f []float64) []float64 { return elasticNet(phi, f, 1, ratio) }},
		{"elastic (alpha=0.8)", func(f []float64) []float64 { return elasticNet(phi, f, 0.8, ratio) }},
		{"huber", func(f []float64) []float64 { return huber(phi, f, 1.35, 0.0001) }},
		{"ridge", func(f []float64) []float64 { return ridge(phi, f, 1, nil) }},
	}
	coefs := make([]*mat.Dense, len(methods))
	for i := range coefs {
		coefs[i] = mat.NewDense(trials, m, nil)
	}
	errs := mat.NewDense(trials, len(methods), nil)

	p = plot.New()
	for j := 0; j < trials; j++ {
		fn := noisy(rnd, f, 0.2)
		for i, method := range methods {
			a := method.fit(fn)
			coefs[i].SetRow(j, a)
			errs.Set(j, i, relativeError(mulVec(phi, a), fn))
		}
		p.Add(line(x, fn, plotutil.Color(j)))
	}
	c = vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")

	plots = nil
	for i, method := range methods {
		plots = append(plots, boxPlot(method.name, coefs[i], 6))
	}
	img = vgimg.New(20*vg.Centimeter, 27*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")

	var names []string
	for i, method := range methods {
		names = append(names, method.name)
		fmt.Printf("%-20s median error %.4f\n", method.name, median(mat.Col(nil, i, errs)))
	}
	p = boxPlot("", errs, 20)
	p.X.Tick.Marker = labelTicks(names)
	p.Y.Label.Text = "Error"
	c = vgimg.New(18*vg.Centimeter, 12*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")

	// Increase the number of terms. The first model has no terms, so it gives
	// zero and its relative error is one.
	const terms = 10
	errs = mat.NewDense(trials, terms, nil)
	for k := 0; k < terms; k++ {
		if k == 0 {
			for j := 0; j < trials; j++ {
				errs.Set(j, k, 1)
			}
			continue
		}
		phi := vandermonde(x, k)
		svd := factorize(phi)
		for j := 0; j < trials; j++ {
			a := solveSVD(svd, noisy(rnd, f, 0.1), 1e-15)
			errs.Set(j, k, relativeError(mulVec(phi, a), f))
		}
	}
	p = boxPlot("", errs, 15)
	p.Y.Label.Text = "Error"
	c = vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// vandermonde returns the matrix with columns that are the powers of x from zero
// up to n-1.
func vandermonde(x []float64, n int) *mat.Dense {
	phi := mat.NewDense(len(x), n, nil)
	phi.Apply(func(i, j int, _ float64) float64 { return math.Pow(x[i], float64(j)) }, phi)
	return phi
}

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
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

// factorize returns the singular value decomposition of a.
func factorize(a mat.Matrix) *mat.SVD {
	var svd mat.SVD
	ok := svd.Factorize(a, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	return &svd
}

// solveSVD returns the least-squares solution of a*x = b with the smallest norm,
// where svd is the decomposition of a. Singular values that are not greater than
// rcond times the largest are taken to be zero.
func solveSVD(svd *mat.SVD, b []float64, rcond float64) []float64 {
	var x mat.VecDense
	svd.SolveVecTo(&x, mat.NewVecDense(len(b), b), svd.Rank(rcond))
	return x.RawVector().Data
}

// noisy returns the elements of f with noise added that has the given standard
// deviation.
func noisy(rnd *rand.Rand, f []float64, sigma float64) []float64 {
	dst := make([]float64, len(f))
	for i, v := range f {
		dst[i] = v + sigma*rnd.NormFloat64()
	}
	return dst
}

var (
	blue   = color.RGBA{R: 31, G: 119, B: 180, A: 255}
	orange = color.RGBA{R: 255, G: 127, B: 14, A: 255}
)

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

// elasticNet returns the x that minimizes
//
//	|a*x - b|₂²/(2n) + alpha*ratio*|x|₁ + alpha*(1-ratio)*|x|₂²/2
//
// where n is the number of rows in a. The first column of a must be constant.
// Its coefficient is the intercept, which is not included in the penalties. This
// is the function minimized by scikit-learn's ElasticNet, and by its Lasso when
// ratio is one.
//
// The nonzero elements of x are found with an active set method like that of
// Lawson and Hanson for non-negative least squares. If the elements that are not
// zero and their signs are known, the solution is that of a linear system.
// Elements are added until none that is zero would improve the solution.
func elasticNet(a *mat.Dense, b []float64, alpha, ratio float64) []float64 {
	const (
		tol     = 1e-13
		maxIter = 1000
	)

	rows, cols := a.Dims()
	l1 := make([]float64, cols)
	l2 := make([]float64, cols)
	norms := make([]float64, cols)
	for j := range norms {
		norms[j] = mat.Norm(a.ColView(j), 2)
		if j != 0 {
			l1[j] = float64(rows) * alpha * ratio
			l2[j] = float64(rows) * alpha * (1 - ratio)
		}
	}

	x := make([]float64, cols)
	sign := make([]float64, cols)
	active := []int{0}
	// Rounding error can make it seem that an element should be added when it
	// should not. If so, it has the wrong sign in the next solution. Do not try
	// it again until another element has been added.
	rejected := make([]bool, cols)
	added := false
	for i := 0; i < maxIter; i++ {
		// Move to the solution for the active elements, removing any that
		// would change sign on the way.
		next := ridgeActive(a, b, l1, l2, sign, active)
		step, drop := 1.0, -1
		for k, j := range active {
			if sign[j]*next[j] < 0 {
				s := x[j] / (x[j] - next[j])
				if s < step {
					step, drop = s, k
				}
			}
		}
		for _, j := range active {
			x[j] += step * (next[j] - x[j])
		}
		if added && step > 0 {
			clear(rejected)
		}
		added = false
		if drop >= 0 {
			x[active[drop]] = 0
			rejected[active[drop]] = step == 0
			active = slices.Delete(active, drop, drop+1)
			continue
		}

		// Add the element that has the most to gain.
		resid := floats.SubTo(make([]float64, rows), b, mulVec(a, x))
		most, add := tol*floats.Norm(b, 2), -1
		for j := range x {
			if rejected[j] || slices.Contains(active, j) {
				continue
			}
			dot := floats.Dot(mat.Col(nil, j, a), resid)
			gain := (math.Abs(dot) - l1[j]) / norms[j]
			if gain > most {
				most, add = gain, j
				sign[j] = math.Copysign(1, dot)
			}
		}
		if add < 0 {
			return x
		}
		active = append(active, add)
		added = true
	}
	log.Fatalf("no elastic net solution found after %d iterations", maxIter)
	return nil
}

// ridgeActive returns the x that minimizes
//
//	|a*x - b|₂²/2 + sum_j(l1[j]*sign[j]*x[j] + l2[j]*x[j]²/2)
//
// where only the active elements of x are not zero.
func ridgeActive(a *mat.Dense, b, l1, l2, sign []float64, active []int) []float64 {
	rows, cols := a.Dims()
	n := len(active)
	sys := mat.NewDense(rows+n, n, nil)
	grad := mat.NewVecDense(n, nil)
	scale := make([]float64, n)
	for k, j := range active {
		col := make([]float64, rows+n)
		mat.Col(col[:rows], j, a)
		col[rows+k] = math.Sqrt(l2[j])
		// The columns differ in size by many orders of magnitude.
		scale[k] = 1 / floats.Norm(col, 2)
		floats.Scale(scale[k], col)
		sys.SetCol(k, col)
		grad.SetVec(k, scale[k]*l1[j]*sign[j])
	}
	var qr mat.QR
	qr.Factorize(sys)

	// The L1 term is linear in x, so move it into the right hand side.
	var shift, sol mat.VecDense
	err := qr.SolveVecTo(&shift, true, grad)
	if err != nil {
		log.Fatal(err)
	}
	rhs := mat.NewVecDense(rows+n, nil)
	copy(rhs.RawVector().Data, b)
	rhs.SubVec(rhs, &shift)
	err = qr.SolveVecTo(&sol, false, rhs)
	if err != nil {
		log.Fatal(err)
	}
	x := make([]float64, cols)
	for k, j := range active {
		x[j] = scale[k] * sol.AtVec(k)
	}
	return x
}

// huber returns the x that, with some scale s, minimizes
//
//	sum_i(s + s*h((a*x - b)[i]/s)) + lambda*|x|₂²
//
// where h(z) is z² when |z| ≤ epsilon and 2*epsilon*|z| - epsilon² otherwise. The
// first column of a must be constant. Its coefficient is the intercept, which is
// not included in the penalty. This is the function minimized by scikit-learn's
// HuberRegressor.
//
// The function is a quadratic if the scale and the points that have |z| > epsilon
// are known. Each step minimizes that quadratic for the scale and points of the
// last solution, and is shortened if it would make the function larger.
func huber(a *mat.Dense, b []float64, epsilon, lambda float64) []float64 {
	const (
		tol     = 1e-7 // Limited by rounding error, since powers of x are nearly dependent.
		maxIter = 100
	)

	// eval returns the value of the function with the best scale for x.
	rows, cols := a.Dims()
	eval := func(x []float64) (f, s float64, resid []float64) {
		resid = mulVec(a, x)
		floats.Sub(resid, b)
		s = huberScale(resid, epsilon)
		f = s*float64(rows) + lambda*floats.Dot(x[1:], x[1:])
		for _, r := range resid {
			r = math.Abs(r)
			if r <= epsilon*s {
				f += r * r / s
			} else {
				f += 2*epsilon*r - epsilon*epsilon*s
			}
		}
		return f, s, resid
	}

	x := ridge(a, b, lambda, nil)
	f, s, resid := eval(x)
	for i := 0; i < maxIter; i++ {
		// Points outside the limit only contribute a gradient.
		inside := mat.NewDense(rows, cols, nil)
		target := make([]float64, rows)
		grad := make([]float64, cols)
		for j, r := range resid {
			if math.Abs(r) <= epsilon*s {
				inside.SetRow(j, a.RawRowView(j))
				target[j] = b[j]
			} else {
				floats.AddScaled(grad, math.Copysign(epsilon*s, r), a.RawRowView(j))
			}
		}
		step := ridge(inside, target, lambda*s, grad)
		floats.Sub(step, x)
		if floats.Norm(mulVec(a, step), 2) < tol*floats.Norm(b, 2) {
			return x
		}
		for {
			next := floats.AddTo(make([]float64, cols), x, step)
			fNext, sNext, residNext := eval(next)
			if fNext <= f {
				x, f, s, resid = next, fNext, sNext, residNext
				break
			}
			floats.Scale(0.5, step)
			if floats.Norm(mulVec(a, step), 2) < tol*floats.Norm(b, 2) {
				return x
			}
		}
	}
	log.Fatalf("no Huber solution found after %d iterations", maxIter)
	return nil
}

// huberScale returns the s that minimizes the function given for huber when a*x
// is fixed.
func huberScale(resid []float64, epsilon float64) float64 {
	r := make([]float64, len(resid))
	for i, v := range resid {
		r[i] = math.Abs(v)
	}
	sort.Float64s(r)
	// Take the points to be outliers in turn, starting with the farthest.
	sum := floats.Dot(r, r)
	inside := len(r)
	for {
		s := math.Sqrt(sum / (float64(len(r)) - float64(len(r)-inside)*epsilon*epsilon))
		if r[inside-1] <= epsilon*s {
			return s
		}
		inside--
		sum -= r[inside] * r[inside]
	}
}

// ridge returns the x that minimizes
//
//	|a*x - b|₂²/2 + lambda*|x|₂²/2 + grad·x
//
// The first column of a must be constant. Its coefficient is the intercept, which
// is not included in the penalty. The last term is ignored if grad is nil.
func ridge(a *mat.Dense, b []float64, lambda float64, grad []float64) []float64 {
	rows, cols := a.Dims()
	sys := mat.NewDense(rows+cols, cols, nil)
	rhs := mat.NewVecDense(rows+cols, nil)
	sys.Slice(0, rows, 0, cols).(*mat.Dense).Copy(a)
	copy(rhs.RawVector().Data, b)
	for j := 1; j < cols; j++ {
		sys.Set(rows+j, j, math.Sqrt(lambda))
	}

	// The columns differ in size by many orders of magnitude.
	scale := make([]float64, cols)
	for j := range scale {
		scale[j] = 1 / mat.Norm(sys.ColView(j), 2)
	}
	sys.Mul(sys, mat.NewDiagDense(cols, scale))
	var qr mat.QR
	qr.Factorize(sys)

	if grad != nil {
		// Move the last term into the right hand side.
		var shift mat.VecDense
		g := floats.MulTo(make([]float64, cols), scale, grad)
		err := qr.SolveVecTo(&shift, true, mat.NewVecDense(cols, g))
		if err != nil {
			log.Fatal(err)
		}
		rhs.SubVec(rhs, &shift)
	}
	var x mat.VecDense
	err := qr.SolveVecTo(&x, false, rhs)
	if err != nil {
		log.Fatal(err)
	}
	return floats.MulTo(scale, scale, x.RawVector().Data)
}

// relativeError returns the size of the difference between got and want, relative
// to the size of want.
func relativeError(got, want []float64) float64 {
	return floats.Distance(got, want, 2) / floats.Norm(want, 2)
}

// mulVec returns the product of a and x.
func mulVec(a mat.Matrix, x []float64) []float64 {
	var dst mat.VecDense
	dst.MulVec(a, mat.NewVecDense(len(x), x))
	return dst.RawVector().Data
}

// boxPlot returns a plot of the distribution of the values in each column of a.
// The columns are numbered from one.
func boxPlot(title string, a *mat.Dense, width vg.Length) *plot.Plot {
	p := plot.New()
	p.Title.Text = title
	_, cols := a.Dims()
	for j := 0; j < cols; j++ {
		b, err := plotter.NewBoxPlot(width, float64(j+1), plotter.Values(mat.Col(nil, j, a)))
		if err != nil {
			log.Fatal(err)
		}
		b.MedianStyle.Color = orange
		b.WhiskerStyle.Dashes = nil
		b.GlyphStyle.Radius = vg.Points(1.5)
		p.Add(b)
	}
	return p
}

func median(x []float64) float64 {
	x = slices.Sorted(slices.Values(x))
	return (x[(len(x)-1)/2] + x[len(x)/2]) / 2
}

// labelTicks marks the integers from one with the given labels.
type labelTicks []string

func (l labelTicks) Ticks(_, _ float64) []plot.Tick {
	ticks := make([]plot.Tick, len(l))
	for i, label := range l {
		ticks[i] = plot.Tick{Value: float64(i + 1), Label: label}
	}
	return ticks
}
