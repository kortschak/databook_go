//go:generate bash -c "rm -f CH12_SEC02_1_GAPPY_[0-9]*.png"
//go:generate gd -o CH12_SEC02_1_GAPPY.md CH12_SEC02_1_GAPPY.go

package main

import (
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
	"gonum.org/v1/gonum/stat"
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
	f := target(x)

	/*{md}
	With every measurement, the coefficients are the inner products of the function
	and the modes.
	*/

	full := slices.Repeat([]float64{1}, n)
	a := mat.NewVecDense(10, nil)
	for j := range 10 {
		a.SetVec(j, inner(x, full, f, mat.Col(nil, j, yharm)))
	}
	var f2 mat.VecDense
	f2.MulVec(yharm, a)
	errFull := floats.Distance(f2.RawVector().Data, f, 2)
	condFull := mat.Cond(innerProducts(x, full, yharm), 2)

	/*{md}
	Each of these trials chooses 8, 16, 24, 32 or 40 of the 81 positions at random. A
	position can be chosen more than once, so there are often fewer measurements than
	that.

	When there are fewer measurements than the ten modes the matrix is singular, and
	many combinations of the modes fit the measurements exactly. The Python code
	solves the equations anyway, and its answers are then mostly rounding error.
	Here, the `reconstruct` function in the helper code below uses the SVD to find the
	combination with the smallest coefficients. The condition number of a singular matrix
	should be infinite, and the large values found here are also rounding error.
	*/

	rnd := rand.New(rand.NewSource(1))
	positions := make([]int, n)
	for i := range positions {
		positions[i] = i
	}
	trials := func(count, sensors int) (masks *mat.Dense, errs, conds []float64) {
		masks = mat.NewDense(n, count, nil)
		errs = make([]float64, count)
		conds = make([]float64, count)
		for i := range count {
			p := sample(rnd, n, sensors, positions)
			masks.SetCol(i, p)
			_, errs[i], conds[i] = reconstruct(x, f, p, yharm)
		}
		return masks, errs, conds
	}

	// mean and variance of the logarithms of the errors and condition numbers
	var errMeans, errVars, condMeans, condVars []float64
	for i := range 5 {
		_, errs, conds := trials(1000, 8*(i+1))
		mean, variance := stat.PopMeanVariance(logs(errs, 1), nil)
		errMeans = append(errMeans, mean)
		errVars = append(errVars, variance)
		mean, variance = stat.PopMeanVariance(logs(conds, 0), nil)
		condMeans = append(condMeans, mean)
		condVars = append(condVars, variance)
	}

	/*{md}
	The last bar in each plot is for all of the measurements. The Python code does not
	take the logarithms of those values, unlike the others, but that is done here. The red
	lines show the variance, not the standard deviation.

	The first bar for the error is lower than that of the Python code, because of the
	different treatment of singular matrices.
	*/

	errMeans = append(errMeans, math.Log(errFull+1))
	errVars = append(errVars, 0)
	condMeans = append(condMeans, math.Log(condFull))
	condVars = append(condVars, 0)

	img := vgimg.New(20*vg.Centimeter, 20*vg.Centimeter)
	drawAligned(draw.New(img),
		errorBarPlot("log(error+1)", errMeans, errVars),
		errorBarPlot("log(condition number)", condMeans, condVars),
	)
	show.PNG(img.Image(), "", "")

	// For 20 measurements, sort great from bad
	masks, errs, conds := trials(200, 20)
	logConds := logs(conds, 0)
	img = vgimg.New(20*vg.Centimeter, 24*vg.Centimeter)
	drawTiles(draw.New(img), 1,
		barPlot("log(condition number) of each trial", logConds, mplBlue, 2),
		histogram("log(error+1)", logs(errs, 1), 50),
		histogram("log(condition number)", logConds, 50),
	)
	show.PNG(img.Image(), "", "")

	/*{md}
	The measurements in each trial are black. There is a column for each trial.
	*/

	img = vgimg.New(24*vg.Centimeter, 10.5*vg.Centimeter)
	sensorMap(masks).Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	/*{md}
	These are the measurements in the eleven trials with the lowest condition numbers,
	and below them those with the highest. The bars are the ten lowest and ten highest
	condition numbers. The lowest are multiplied by 100 to make them visible.
	*/

	order := make([]int, len(conds))
	sorted := slices.Clone(conds)
	floats.Argsort(sorted, order)
	pick := func(trials []int) *mat.Dense {
		rows := mat.NewDense(len(trials), n, nil)
		for i, j := range trials {
			rows.SetRow(i, mat.Col(nil, j, masks))
		}
		return rows
	}
	ends := make([]float64, 30)
	floats.ScaleTo(ends[:10], 100, sorted[:10])
	copy(ends[20:], sorted[len(sorted)-10:])
	img = vgimg.New(20*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 1,
		sensorMap(pick(order[:11])),
		sensorMap(pick(order[len(order)-11:])),
		barPlot("", ends, mplBlue, 12),
	)
	show.PNG(img.Image(), "", "")

	// Random measurements of an image
	const m = 30
	q := mat.NewDense(m, m, nil)
	q.Apply(func(_, _ int, _ float64) float64 { return -rnd.Float64() }, q)
	pixels := make([]int, m*m)
	for i := range pixels {
		pixels[i] = i
	}
	plots := []*plot.Plot{gridMap(q)}
	for _, sensors := range []int{200, 40} {
		var measured mat.Dense
		measured.MulElem(q, mat.NewDense(m, m, sample(rnd, m*m, sensors, pixels)))
		plots = append(plots, gridMap(&measured))
	}
	img = vgimg.New(20*vg.Centimeter, 20*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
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

// sample returns a mask that is one at n positions chosen at random from those in
// from, and is otherwise zero. A position may be chosen more than once.
func sample(rnd *rand.Rand, size, n int, from []int) []float64 {
	at := make([]int, n)
	for i := range at {
		at[i] = from[rnd.Intn(len(from))]
	}
	return mask(size, at)
}

// mask returns a slice that is one at the given positions and is otherwise zero.
func mask(size int, at []int) []float64 {
	p := make([]float64, size)
	for _, i := range at {
		p[i] = 1
	}
	return p
}

// reconstruct returns the reconstruction of f from its values where the mask p is
// one, its L2 error, and the condition number of the matrix that was solved.
func reconstruct(x, f, p []float64, modes *mat.Dense) (rec []float64, dist, cond float64) {
	_, c := modes.Dims()
	b := mat.NewVecDense(c, nil)
	for j := range c {
		b.SetVec(j, inner(x, p, f, mat.Col(nil, j, modes)))
	}
	var svd mat.SVD
	ok := svd.Factorize(innerProducts(x, p, modes), mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	// The rank is no more than the number of measurements.
	rank := min(int(floats.Sum(p)), c)
	var a, dst mat.VecDense
	svd.SolveVecTo(&a, b, rank)
	dst.MulVec(modes, &a)
	rec = dst.RawVector().Data
	return rec, floats.Distance(rec, f, 2), svd.Cond()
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

// logs returns the natural logarithms of the values in v after adding offset.
func logs(v []float64, offset float64) []float64 {
	dst := make([]float64, len(v))
	for i, v := range v {
		dst[i] = math.Log(v + offset)
	}
	return dst
}

// errorBarPlot returns a plot of the values in v against their indices, with lines
// that extend above and below them by the values in errs.
func errorBarPlot(title string, v, errs []float64) *plot.Plot {
	pts := struct {
		plotter.XYs
		plotter.YErrors
	}{
		XYs:     make(plotter.XYs, len(v)),
		YErrors: make(plotter.YErrors, len(v)),
	}
	for i, y := range v {
		pts.XYs[i] = plotter.XY{X: float64(i), Y: y}
		pts.YErrors[i].Low, pts.YErrors[i].High = errs[i], errs[i]
	}
	e, err := plotter.NewYErrorBars(pts)
	if err != nil {
		log.Fatal(err)
	}
	e.LineStyle.Color = color.RGBA{R: 255, A: 255}
	e.LineStyle.Width = 1.5
	e.CapWidth = 8
	p := barPlot(title, v, mplBlue, 50)
	p.Add(e)
	return p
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

// histogram returns a plot of the distribution of the values in v.
func histogram(title string, v []float64, bins int) *plot.Plot {
	h, err := plotter.NewHist(plotter.Values(v), bins)
	if err != nil {
		log.Fatal(err)
	}
	h.FillColor = mplBlue
	h.LineStyle.Width = 0
	p := plot.New()
	p.Title.Text = title
	p.Add(h)
	return p
}

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}

// sensorMap returns a plot with a row for each row of masks, starting at the
// bottom, that is black where the mask is one.
func sensorMap(masks mat.Matrix) *plot.Plot {
	var neg mat.Dense
	neg.Scale(-1, masks)
	return heatMap(&neg)
}

// gridMap returns a plot of the elements of a with lines between them.
func gridMap(a mat.Matrix) *plot.Plot {
	p := heatMap(a)
	p.HideAxes()
	r, c := a.Dims()
	for i := range r + 1 {
		y := float64(i)
		p.Add(line(plotter.XYs{{X: 0, Y: y}, {X: float64(c), Y: y}}, color.Black, 0.5))
	}
	for j := range c + 1 {
		x := float64(j)
		p.Add(line(plotter.XYs{{X: x, Y: 0}, {X: x, Y: float64(r)}}, color.Black, 0.5))
	}
	return p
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

func line(xy plotter.XYs, col color.Color, width vg.Length) *plotter.Line {
	l, err := plotter.NewLine(xy)
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	l.LineStyle.Width = width
	return l
}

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
