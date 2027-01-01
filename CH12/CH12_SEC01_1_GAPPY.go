//go:generate bash -c "rm -f CH12_SEC01_1_GAPPY_[0-9]*.png"
//go:generate gd -o CH12_SEC01_1_GAPPY.md CH12_SEC01_1_GAPPY.go

package main

import (
	"cmp"
	"fmt"
	"image"
	"image/color"
	"log"
	"math"
	"math/rand"
	"slices"

	"github.com/kortschak/gd/show"

	drawimg "golang.org/x/image/draw"

	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/integrate"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/palette/moreland"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	x, yharm := harmonicModes()
	n := len(x)

	img := vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	modesMap := heatMap(yharm.T())
	modesMap.HideAxes()
	modesMap.Draw(draw.New(img))
	show.PNG(img.Image(), "", "The first ten modes, with the first at the bottom")

	f := target(x)
	full := slices.Repeat([]float64{1}, n)
	m := innerProducts(x, full, yharm)
	condFull := mat.Cond(m, 2)
	fmt.Printf("Condition number of M: %.4f\n", condFull)

	/*{md}
	With every measurement, the coefficients are the inner products of the function
	and the modes. This assumes that the modes are orthogonal, which they are not quite,
	since they have been cut off at -4 and 4.
	*/

	a := mat.NewVecDense(10, nil)
	for j := range 10 {
		a.SetVec(j, inner(x, full, f, mat.Col(nil, j, yharm)))
	}
	var f2 mat.VecDense
	f2.MulVec(yharm, a)

	recPlot := plot.New()
	addLine := func(name string, y []float64, col color.Color) {
		l := line(slicesToXYs(x, y), col, 1.5)
		recPlot.Add(l)
		recPlot.Legend.Add(name, l)
	}
	recPlot.Legend.Top = true
	addLine("f", f, color.Black)
	addLine("all", f2.RawVector().Data, color.RGBA{R: 255, A: 255})

	// The first elements are for the reconstruction from every measurement.
	errs := []float64{floats.Distance(f2.RawVector().Data, f, 2)}
	conds := []float64{condFull}

	/*{md}
	Next, the function is reconstructed from random measurements at about 20% of the
	positions, three times.
	*/

	rnd := rand.New(rand.NewSource(1))
	var (
		masks    [][]float64
		matrices = []*mat.SymDense{m}
	)
	colors := []color.Color{
		color.RGBA{G: 128, A: 255},
		color.RGBA{R: 191, B: 191, A: 255},
		color.RGBA{B: 255, A: 255},
	}
	for j, col := range colors {
		s := make([]float64, n)
		for i := range s {
			if rnd.Float64() > 0.8 { // grab 20% random measurements
				s[i] = 1
			}
		}
		masks = append(masks, s)
		matrices = append(matrices, innerProducts(x, s, yharm))

		rec, dist, cond := reconstruct(x, f, s, yharm)
		fmt.Printf("Condition number of M%d: %.4f\n", j+1, cond)
		addLine(fmt.Sprintf("trial %d", j+1), rec, col)
		errs = append(errs, dist)
		conds = append(conds, cond)
	}

	/*{md}
	The bars are for all of the measurements and then for the three trials. The Python
	code uses one for the condition number of the first of them, but its real value is
	used here.
	*/

	logConds := logs(conds, 0)
	floats.AddConst(1, logConds)
	img = vgimg.New(24*vg.Centimeter, 24*vg.Centimeter)
	drawAligned(draw.New(img),
		recPlot,
		barPlot("log(condition number)+1", logConds, mplBlue, 80),
		barPlot("Error", errs, mplBlue, 80),
	)
	show.PNG(img.Image(), "", "")

	// The modes and the positions of the measurements
	plots := []*plot.Plot{modesMap}
	for _, s := range masks {
		p := plot.New()
		p.Add(bars(s, mplBlue, 4))
		p.X.Min, p.X.Max = -0.5, float64(n)-0.5
		p.HideAxes()
		plots = append(plots, p)
	}
	img = vgimg.New(24*vg.Centimeter, 24*vg.Centimeter)
	drawAligned(draw.New(img), plots...)
	show.PNG(img.Image(), "", "")

	/*{md}
	These are the matrices of the inner products of the modes, first using all of the
	measurements and then for the three trials. The first element of each is at the
	top left. The Python code has it at the bottom right, and leaves out the last row and
	column.
	*/

	plots = nil
	for _, m := range matrices {
		flipped := mat.NewDense(10, 10, nil)
		flipped.Apply(func(i, j int, _ float64) float64 { return m.At(9-i, j) }, flipped)
		p := heatMap(flipped)
		p.HideAxes()
		plots = append(plots, p)
	}
	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")

	/*{md}
	The modes can also be found numerically, as the eigenvectors of a matrix that
	approximates the differential equation. Gonum does not have a solver that finds only
	some eigenvalues, like that of SciPy, but this matrix is small so all of them are
	found. The signs of eigenvectors are arbitrary, and are chosen here to match the
	modes above. The higher modes differ from those because they are not close to zero
	at -4 and 4, where this method sets their slopes to zero.
	*/

	img = vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	p := heatMap(finiteDifferenceModes(x, yharm).T())
	p.HideAxes()
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// harmonicModes returns the first ten modes of the quantum harmonic oscillator,
// which are Gauss-Hermite functions, in the columns of a matrix with a row for
// each element of x. The derivatives in them are found using the FFT.
func harmonicModes() (x []float64, modes *mat.Dense) {
	const (
		l  = 10.0 // define domain
		dx = 0.1
		n  = 200
	)
	x = floats.Span(make([]float64, n), -l, l-dx)
	ye := make([]float64, n)
	for i, x := range x {
		ye[i] = math.Exp(-x * x)
	}
	fft := fourier.NewFFT(n)
	coeffs := fft.Coefficients(nil, ye)

	modes = mat.NewDense(n, 10, nil)
	norm := math.Sqrt(math.Sqrt(math.Pi)) * n // The FFT is not normalized.
	for j := range 10 {
		for i, d := range fft.Sequence(nil, coeffs) {
			modes.Set(i, j, d*math.Exp(x[i]*x[i]/2)/norm)
		}
		// Differentiate for the next mode, and include the change in its
		// sign and norm.
		for i := range coeffs {
			coeffs[i] *= complex(0, -2*math.Pi*fft.Freq(i)/dx)
		}
		norm *= math.Sqrt(float64(2 * (j + 1)))
	}

	// keep only -4<=x<=4
	const from, to = n/2 - 40, n/2 + 41
	return x[from:to], mat.DenseCopyOf(modes.Slice(from, to, 0, 10))
}

// target returns the function that is to be reconstructed.
func target(x []float64) []float64 {
	f := make([]float64, len(x))
	for i, x := range x {
		f[i] = math.Exp(-(x-0.5)*(x-0.5)) + 3*math.Exp(-2*(x+1.5)*(x+1.5))
	}
	return f
}

// reconstruct returns the reconstruction of f from its values where the mask p is
// one, its L2 error, and the condition number of the matrix that was solved.
func reconstruct(x, f, p []float64, modes *mat.Dense) (rec []float64, dist, cond float64) {
	_, c := modes.Dims()
	b := mat.NewVecDense(c, nil)
	for j := range c {
		b.SetVec(j, inner(x, p, f, mat.Col(nil, j, modes)))
	}
	m := innerProducts(x, p, modes)
	var a, dst mat.VecDense
	err := a.SolveVec(m, b)
	if err != nil {
		log.Fatal(err)
	}
	dst.MulVec(modes, &a)
	rec = dst.RawVector().Data
	return rec, floats.Distance(rec, f, 2), mat.Cond(m, 2)
}

// innerProducts returns the matrix of the inner products of the modes, using only
// the positions where the mask p is one.
func innerProducts(x, p []float64, modes *mat.Dense) *mat.SymDense {
	_, c := modes.Dims()
	cols := make([][]float64, c)
	for j := range cols {
		cols[j] = mat.Col(nil, j, modes)
	}
	m := mat.NewSymDense(c, nil)
	for j := range cols {
		for k := range j + 1 {
			m.SetSym(j, k, inner(x, p, cols[j], cols[k]))
		}
	}
	return m
}

// inner returns the integral over x of the product of p, a and b.
func inner(x, p, a, b []float64) float64 {
	y := floats.MulTo(make([]float64, len(x)), a, b)
	return integrate.Trapezoidal(x, floats.MulTo(y, y, p))
}

// finiteDifferenceModes returns the modes of the quantum harmonic oscillator with
// the ten lowest energies, found by finite differences. The signs of the modes are
// chosen to match the columns of like.
func finiteDifferenceModes(x []float64, like *mat.Dense) *mat.Dense {
	n := len(x)
	dx := x[1] - x[0]
	a := mat.NewDense(n-2, n-2, nil)
	for j := range n - 2 {
		a.Set(j, j, 2+dx*dx*x[j+1]*x[j+1])
		if j > 0 {
			a.Set(j, j-1, -1)
			a.Set(j-1, j, -1)
		}
	}
	// The slopes are zero at the ends.
	a.Set(0, 0, a.At(0, 0)-4.0/3)
	a.Set(0, 1, a.At(0, 1)+1.0/3)
	a.Set(n-3, n-3, a.At(n-3, n-3)-4.0/3)
	a.Set(n-3, n-4, a.At(n-3, n-4)+1.0/3)

	var eig mat.Eigen
	ok := eig.Factorize(a, mat.EigenRight)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	vals := eig.Values(nil)
	var vecs mat.CDense
	eig.VectorsTo(&vecs)
	order := make([]int, len(vals))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(i, j int) int { return cmp.Compare(real(vals[i]), real(vals[j])) })

	_, c := like.Dims()
	modes := mat.NewDense(n, c, nil)
	for j := range c {
		v := make([]float64, n)
		for i := range n - 2 {
			v[i+1] = real(vecs.At(i, order[j]))
		}
		v[0] = (4*v[1] - v[2]) / 3
		v[n-1] = (4*v[n-2] - v[n-3]) / 3

		norm := math.Sqrt(integrate.Trapezoidal(x, floats.MulTo(make([]float64, n), v, v)))
		if floats.Dot(v, mat.Col(nil, j, like)) < 0 {
			norm = -norm
		}
		floats.Scale(1/norm, v)
		modes.SetCol(j, v)
	}
	return modes
}

// logs returns the natural logarithms of the values in v after adding offset.
func logs(v []float64, offset float64) []float64 {
	dst := make([]float64, len(v))
	for i, v := range v {
		dst[i] = math.Log(v + offset)
	}
	return dst
}

// heatMap returns a plot of the elements of a with the first row at the bottom.
func heatMap(a mat.Matrix) *plot.Plot {
	colors := moreland.BlackBody().Palette(256).Colors()
	lo, hi := mat.Min(a), mat.Max(a)
	r, c := a.Dims()
	img := image.NewRGBA(image.Rect(0, 0, c, r))
	for i := range r {
		for j := range c {
			img.Set(j, r-1-i, colors[int(255*(a.At(i, j)-lo)/(hi-lo))])
		}
	}
	p := plot.New()
	// Enlarge the image first, since pixels are blurred when it is drawn.
	p.Add(plotter.NewImage(enlarged(img), 0, 0, float64(c), float64(r)))
	return p
}

// enlarged returns img with each pixel repeated to make it at least 1000 pixels
// wide and high.
func enlarged(img image.Image) image.Image {
	rect := img.Bounds()
	dx, dy := rect.Dx(), rect.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, dx*(1+999/dx), dy*(1+999/dy)))
	drawimg.NearestNeighbor.Scale(dst, dst.Bounds(), img, rect, drawimg.Over, nil)
	return dst
}

// barPlot returns a plot of the values in v against their indices.
func barPlot(title string, v []float64, col color.Color, width vg.Length) *plot.Plot {
	p := plot.New()
	p.Title.Text = title
	p.Add(bars(v, col, width))
	p.X.Min, p.X.Max = -1, float64(len(v)) // Leave room for the bars at the ends.
	return p
}

func bars(v []float64, col color.Color, width vg.Length) *plotter.BarChart {
	b, err := plotter.NewBarChart(plotter.Values(v), width)
	if err != nil {
		log.Fatal(err)
	}
	b.Color = col
	b.LineStyle.Width = 0
	return b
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
