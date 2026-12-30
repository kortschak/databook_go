//go:generate bash -c "rm -f CH04_SEC06_1_kFoldValidation*.png"
//go:generate gd -o CH04_SEC06_1_kFoldValidation.md CH04_SEC06_1_kFoldValidation.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"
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
	const (
		n = 100
		l = 4
		m = 21 // Number of polynomial terms
	)
	rnd := rand.New(rand.NewSource(1))
	x := floats.Span(make([]float64, n), 0, l)
	f := floats.MulTo(make([]float64, n), x, x) // parabola with 100 data points
	phi := vandermonde(x, m)                    // build matrix A
	svd := factorize(phi)

	/*{md}
	Gonum does not provide the lasso, so it is in the helper code below. The columns
	of `phi` range in size over many orders of magnitude, and scikit-learn's lasso
	gives warnings that it stops before it reaches the solution. The method used
	here finds the solution, so the coefficients are not the same as in Python. The
	Python code also leaves out the intercept that is fitted by the lasso, and here
	it is the coefficient of the constant column of `phi`.
	*/

	methods := []struct {
		name string
		fit  func(f []float64) []float64
	}{
		{"pinv", func(f []float64) []float64 { return solveSVD(svd, f, 1e-15) }},
		{"lstsq", func(f []float64) []float64 { return solveSVD(svd, f, n*(math.Nextafter(1, 2)-1)) }},
		{"lasso", func(f []float64) []float64 { return elasticNet(phi, f, 1, 1) }},
	}
	trials := []int{2, 10, 100}
	plots := make([]*plot.Plot, len(methods)*len(trials))
	loadings := make([][]float64, len(methods)) // Average loadings of three methods
	for j, count := range trials {
		for i := range loadings {
			loadings[i] = make([]float64, m)
		}
		for k := 0; k < count; k++ {
			fn := noisy(rnd, f, 0.2)
			for i, method := range methods {
				floats.AddScaled(loadings[i], 1/float64(count), method.fit(fn))
			}
		}
		for i, method := range methods {
			plots[i*len(trials)+j] = barPlot(fmt.Sprintf("%s, %d trials", method.name, count), loadings[i], 4)
		}
	}
	img := vgimg.New(20*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), len(trials), plots...)
	show.PNG(img.Image(), "", "")

	/*{md}
	As in the Python code, the threshold only keeps loadings that are greater than
	0.2, so it removes negative loadings of any size. The Python code plots the
	original loadings again in place of the thresholded loadings.
	*/

	thresholded := make([][]float64, len(methods))
	for i, a := range loadings {
		thresholded[i] = make([]float64, m)
		for j, v := range a {
			if v > 0.2 {
				thresholded[i][j] = v
			}
		}
	}
	var names []string
	for _, method := range methods {
		names = append(names, method.name)
	}
	img = vgimg.New(18*vg.Centimeter, 20*vg.Centimeter)
	drawTiles(draw.New(img), 1,
		groupedBars("Unthresholded", names, loadings),
		groupedBars("Thresholded", names, thresholded),
	)
	show.PNG(img.Image(), "", "")

	x = floats.Span(make([]float64, 2*n), 0, 2*l)
	x1, x2 := x[:n], x[n:]                             // Train and test
	fTrain := floats.MulTo(make([]float64, n), x1, x1) // Train parabola x = [0,4]
	fTest := floats.MulTo(make([]float64, n), x2, x2)  // Test parabola x = [4,8]
	phiI := vandermonde(x1, m)                         // interpolation key
	phiE := vandermonde(x2, m)                         // extrapolation key

	// Compute inter/extra-polation scores
	var eni, ene []float64
	var labels []string
	for i, a := range slices.Concat(loadings, thresholded) {
		eni = append(eni, relativeError(mulVec(phiI, a), fTrain))
		ene = append(ene, relativeError(mulVec(phiE, a), fTest))
		kind := "unthresholded"
		if i >= len(methods) {
			kind = "thresholded"
		}
		labels = append(labels, fmt.Sprint(i))
		fmt.Printf("%d: %-5s %-13s interpolation error %.3g, extrapolation error %.3g\n",
			i, names[i%len(methods)], kind, eni[i], ene[i])
	}
	plots = []*plot.Plot{
		barPlot("Interpolation", eni, 20), barPlot("Extrapolation", ene, 20),
		barPlot("Interpolation (detail)", eni, 20), barPlot("Extrapolation (detail)", ene, 20),
	}
	for _, p := range plots {
		p.NominalX(labels...)
	}
	plots[2].Y.Min, plots[2].Y.Max = 0, 0.01
	plots[3].Y.Min, plots[3].Y.Max = 0, 0.1
	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")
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

// noisy returns the elements of f with noise added that has the given standard
// deviation.
func noisy(rnd *rand.Rand, f []float64, sigma float64) []float64 {
	dst := make([]float64, len(f))
	for i, v := range f {
		dst[i] = v + sigma*rnd.NormFloat64()
	}
	return dst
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

// groupedBars returns a plot of each of the sets of values side by side.
func groupedBars(title string, names []string, values [][]float64) *plot.Plot {
	const width = 5
	p := plot.New()
	p.Title.Text = title
	p.Legend.Top = true
	for i, v := range values {
		bars, err := plotter.NewBarChart(plotter.Values(v), width)
		if err != nil {
			log.Fatal(err)
		}
		bars.Color = []color.Color{blue, orange, green}[i]
		bars.LineStyle.Width = 0
		bars.Offset = width * vg.Length(i-1)
		p.Add(bars)
		p.Legend.Add(names[i], bars)
	}
	return p
}

var (
	orange = color.RGBA{R: 255, G: 127, B: 14, A: 255}
	green  = color.RGBA{R: 44, G: 160, B: 44, A: 255}
)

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
