//go:generate bash -c "rm -f CH04_SEC05_1_CrossValidate*.png"
//go:generate gd -o CH04_SEC05_1_CrossValidate.md CH04_SEC05_1_CrossValidate.go

package main

import (
	"image/color"
	"log"
	"math"
	"math/rand"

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
		n      = 200
		l      = 8
		m      = 30 // number of model terms
		trials = 100
	)
	x := floats.Span(make([]float64, n), 0, l)
	x1, x2 := x[:n/2], x[n/2:] // Train and test
	fTrain := square(x1)       // Train parabola x = [0,4]
	fTest := square(x2)        // Test parabola x = [4,8]

	p := plot.New()
	p.Add(
		line(x1, fTrain, color.RGBA{R: 255, A: 255}),
		line(x2, fTest, color.RGBA{B: 255, A: 255}),
	)
	c := vgimg.New(12*vg.Centimeter, 12*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")

	/*{md}
	The plots number the models from one. As in the Python code, model number `i` has
	the powers of x from zero to `i-2`, so the first model has no terms. It always
	gives zero, which is a relative error of one. The fourth and later models can fit
	the parabola. Singular values smaller than 1e-15 of the
	largest are ignored, as they are by NumPy's `pinv`.
	*/

	rnd := rand.New(rand.NewSource(1))
	eni := mat.NewDense(trials, m, nil) // interpolation error
	ene := mat.NewDense(trials, m, nil) // extrapolation error
	for k := 0; k < m; k++ {
		if k == 0 {
			for j := 0; j < trials; j++ {
				eni.Set(j, k, 1)
				ene.Set(j, k, 1)
			}
			continue
		}
		phiI := vandermonde(x1, k) // interpolation key
		phiE := vandermonde(x2, k) // extrapolation key
		svd := factorize(phiI)
		for j := 0; j < trials; j++ {
			fn := make([]float64, len(fTrain))
			for i, v := range fTrain {
				fn[i] = v + 0.1*rnd.NormFloat64()
			}
			a := solveSVD(svd, fn, 1e-15)
			eni.Set(j, k, relativeError(mulVec(phiI, a), fTrain))
			ene.Set(j, k, relativeError(mulVec(phiE, a), fTest)) // use loadings from x in [0,4]
		}
	}
	var logEne mat.Dense
	logEne.Apply(func(_, _ int, v float64) float64 { return math.Log(v + 1) }, ene)

	const width = 4
	plots := []*plot.Plot{
		boxPlot("Interpolation", eni, width), boxPlot("Interpolation (detail)", eni, width),
		boxPlot("Extrapolation", ene, width), boxPlot("Extrapolation, log(error+1)", &logEne, width),
	}
	plots[0].Y.Min, plots[0].Y.Max = 0, 0.7
	plots[1].Y.Min, plots[1].Y.Max = 0, 0.02
	plots[3].Y.Min, plots[3].Y.Max = 0, 30
	img := vgimg.New(20*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// square returns the squares of the elements of x.
func square(x []float64) []float64 {
	return floats.MulTo(make([]float64, len(x)), x, x)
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

var orange = color.RGBA{R: 255, G: 127, B: 14, A: 255}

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
