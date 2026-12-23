//go:generate bash -c "rm -f CH03_SEC03_2_AudioCS*.png"
//go:generate gd -o CH03_SEC03_2_AudioCS.md CH03_SEC03_2_AudioCS.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/cmplx"
	"math/rand"
	"slices"
	"sort"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/optimize/convex/lp"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	// Generate signal and its power spectral density
	n := 4096 // points in high resolution signal
	t := floats.Span(make([]float64, n), 0, 1)
	x := make([]float64, n)
	for i, v := range t {
		x[i] = math.Cos(2*97*math.Pi*v) + math.Cos(2*777*math.Pi*v)
	}

	/*{md}
	The Python code samples with replacement. Here all the samples are different,
	since a repeated sample adds no information and makes the linear program below
	singular.
	*/

	// Randomly sample signal
	p := 128 // num. random samples, p = n/32
	perm := rand.New(rand.NewSource(1)).Perm(n)[:p]
	tSample := make([]float64, p)
	y := make([]float64, p)
	for i, j := range perm {
		tSample[i] = t[j]
		y[i] = x[j]
	}

	/*{md}
	The Python code builds all of Psi, the discrete cosine transform of the identity
	matrix, and then takes the sampled rows. Here only those rows are calculated.
	SciPy's `dct` is type II by default, and Gonum's `DCT` is type I. The type II
	transform is provided by `QuarterWaveFFT`.
	*/

	// Solve compressed sensing problem
	theta := dctRows(n, perm)                              // Measure rows of Psi
	xRecon := reconstruct(cosamp(theta, y, 10, 1e-10, 10)) // CS via matching pursuit

	// Plot
	plots := [][]*plot.Plot{
		{signalPlot("Signal", t, x, color.RGBA{A: 255}), psdPlot(x, color.RGBA{A: 255})},
		{signalPlot("Reconstruction", t, xRecon, color.RGBA{R: 255, A: 255}), psdPlot(xRecon, color.RGBA{R: 255, A: 255})},
	}
	samples := scatter(tSample, y, color.RGBA{R: 255, A: 255}, draw.CrossGlyph{})
	samples.GlyphStyle.Radius = 5
	plots[0][0].Add(samples)
	setWindow(plots[0][0]) // Adding the samples extends the axes.
	img := vgimg.New(20*vg.Centimeter, 18*vg.Centimeter)
	tiles := draw.Tiles{Rows: 2, Cols: 2, PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter}
	for i, row := range plot.Align(plots, tiles, draw.New(img)) {
		for j, c := range row {
			plots[i][j].Draw(c)
		}
	}
	show.PNG(img.Image(), "", "")

	// L1-minimization
	xL1 := reconstruct(minL1(theta, y))
	fmt.Printf("relative error of matching pursuit: %.2g\n", floats.Distance(xRecon, x, 2)/floats.Norm(x, 2))
	fmt.Printf("relative error of L1-minimization: %.2g\n", floats.Distance(xL1, x, 2)/floats.Norm(x, 2))
}

/*{md}
The code below is helper code only.
*/

// dctRows returns the given rows of the type II discrete cosine transform of the
// n×n identity matrix.
func dctRows(n int, rows []int) *mat.Dense {
	dst := mat.NewDense(len(rows), n, nil)
	fft := fourier.NewQuarterWaveFFT(n)
	for i, j := range rows {
		row := dst.RawRowView(i)
		row[j] = 0.5 // CosSequence gives twice SciPy's type II transform.
		fft.CosSequence(row, row)
	}
	return dst
}

// cosamp returns an approximate solution, s, to phi*s = u with no more than k
// non-zero elements, found by compressive sampling matching pursuit. It stops
// when the norm of the residual is less than tol or after maxIter iterations.
//
// See Needell and Tropp https://arxiv.org/abs/0803.2392.
func cosamp(phi *mat.Dense, u []float64, k int, tol float64, maxIter int) []float64 {
	rows, cols := phi.Dims()
	target := mat.NewVecDense(rows, u)
	s := mat.NewVecDense(cols, nil)
	resid := mat.VecDenseCopyOf(target)
	for i := 0; i < maxIter && mat.Norm(resid, 2) >= tol; i++ {
		// Add the elements that best explain the residual to the
		// elements already in use.
		var proxy mat.VecDense
		proxy.MulVec(phi.T(), resid)
		support := largest(proxy.RawVector().Data, 2*k)
		for j, v := range s.RawVector().Data {
			if v != 0 && !slices.Contains(support, j) {
				support = append(support, j)
			}
		}

		// Fit using only those elements and keep the largest of them.
		sub := mat.NewDense(rows, len(support), nil)
		for j, idx := range support {
			sub.ColView(j).(*mat.VecDense).CopyVec(phi.ColView(idx))
		}
		var fit mat.VecDense
		err := fit.SolveVec(sub, target)
		if err != nil {
			log.Fatal(err)
		}
		s.Zero()
		for _, j := range largest(fit.RawVector().Data, k) {
			s.SetVec(support[j], fit.AtVec(j))
		}

		resid.MulVec(phi, s)
		resid.SubVec(target, resid)
	}
	return s.RawVector().Data
}

// largest returns the indices of the n elements of s with the greatest magnitude.
func largest(s []float64, n int) []int {
	idx := make([]int, len(s))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool { return math.Abs(s[idx[i]]) > math.Abs(s[idx[j]]) })
	return idx[:n]
}

// reconstruct returns the signal with the coefficients s in the basis Psi.
//
// CosCoefficients is the type III transform. Like SciPy's idct, which the Python
// code uses, it gives the first coefficient half the weight that it has in Psi
// and so in the measurements. The coefficient is doubled to correct this.
func reconstruct(s []float64) []float64 {
	x := slices.Clone(s)
	x[0] *= 2
	return fourier.NewQuarterWaveFFT(len(x)).CosCoefficients(x, x)
}

func signalPlot(title string, t, x []float64, col color.Color) *plot.Plot {
	p := plot.New()
	p.Title.Text = title
	p.X.Label.Text = "Time (s)"
	p.Add(line(t, x, col))
	setWindow(p)
	return p
}

// setWindow limits p to a short section of the signal.
func setWindow(p *plot.Plot) {
	p.X.Min, p.X.Max = 1024.0/4096, 1280.0/4096
	p.Y.Min, p.Y.Max = -2, 2
}

// psdPlot returns a plot of the power spectral density of x.
func psdPlot(x []float64, col color.Color) *plot.Plot {
	n := len(x)
	psd := make([]float64, n/2)
	for i, v := range fourier.NewFFT(n).Coefficients(nil, x)[:n/2] {
		psd[i] = real(v*cmplx.Conj(v)) / float64(n)
	}
	p := plot.New()
	p.Title.Text = "Power Spectral Density"
	p.X.Label.Text = "Frequency (Hz)"
	p.Add(line(indices(n/2), psd, col))
	p.X.Min, p.X.Max = 0, 1024
	p.Y.Min, p.Y.Max = 0, 1200
	return p
}

// indices returns the integers from zero up to n as floating point values.
func indices(n int) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = float64(i)
	}
	return x
}

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	return l
}

func scatter(x, y []float64, col color.Color, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle.Color = col
	s.GlyphStyle.Shape = glyph
	return s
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
