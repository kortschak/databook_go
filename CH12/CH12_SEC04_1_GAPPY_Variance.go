//go:generate bash -c "rm -f CH12_SEC04_1_GAPPY_Variance_[0-9]*.png"
//go:generate gd -o CH12_SEC04_1_GAPPY_Variance.md CH12_SEC04_1_GAPPY_Variance.go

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

	// Method 1. Start with the maximum of each mode
	var maxima, minima []int
	for j := range 10 { // walk through the modes
		mode := mat.Col(nil, j, yharm)
		maxima = append(maxima, floats.MaxIdx(mode))
		if j > 0 { // no minimum on first mode
			minima = append(minima, floats.MinIdx(mode))
		}
	}
	rec, errMax, condMax := reconstruct(x, f, mask(n, maxima), yharm)

	/*{md}
	Half of the modes are symmetric, so most of those have two equal maxima. Which is
	used depends on rounding errors. The positions differ from those that the Python code
	chooses, and so do the reconstruction and its condition number. The same is true
	of the minima, which are used below.
	*/

	img := vgimg.New(16*vg.Centimeter, 12*vg.Centimeter)
	comparison(x, f, rec).Draw(draw.New(img))
	show.PNG(img.Image(), "", "Maxima of the modes")

	// Method 2. Start with the maximum and minimum of each mode
	rec, errBoth, condBoth := reconstruct(x, f, mask(n, append(maxima, minima...)), yharm)
	img = vgimg.New(16*vg.Centimeter, 12*vg.Centimeter)
	comparison(x, f, rec).Draw(draw.New(img))
	show.PNG(img.Image(), "", "Maxima and minima of the modes")

	// Method 3. Search for extrema, then select random N sensors
	var extrema []int
	masks := mat.NewDense(10, n, nil)
	for j := range 10 { // walk through the modes
		at := localExtrema(mat.Col(nil, j, yharm))
		masks.SetRow(j, mask(n, at))
		extrema = append(extrema, at...)
	}
	img = vgimg.New(20*vg.Centimeter, 16*vg.Centimeter)
	drawAligned(draw.New(img), heatMap(yharm.T()), sensorMap(masks))
	show.PNG(img.Image(), "", "The modes, and all of their maxima and minima")

	rec, errAll, condAll := reconstruct(x, f, mask(n, extrema), yharm)
	img = vgimg.New(16*vg.Centimeter, 12*vg.Centimeter)
	comparison(x, f, rec).Draw(draw.New(img))
	show.PNG(img.Image(), "", "All maxima and minima of the modes")

	// select random 20 - shuffle
	rnd := rand.New(rand.NewSource(1))
	errs := make([]float64, 100)
	conds := make([]float64, 100)
	for i := range errs {
		_, errs[i], conds[i] = reconstruct(x, f, sample(rnd, n, 20, extrema), yharm)
	}
	img = vgimg.New(20*vg.Centimeter, 16*vg.Centimeter)
	drawAligned(draw.New(img),
		barPlot("log(condition number)", logs(conds, 0), gray, 4),
		barPlot("log(error+1)", logs(errs, 1), gray, 4),
	)
	show.PNG(img.Image(), "", "Twenty of the maxima and minima, chosen at random")

	/*{md}
	Method to compare: Willcox condition number

	Each sensor is put where it gives the lowest condition number, as in
	[CH12_SEC03_1_GAPPY_ConditionNumber](CH12_SEC03_1_GAPPY_ConditionNumber.md). As
	explained there, the first nine positions are decided by rounding errors, and the first
	nine errors are lower than those of the Python code because `reconstruct` treats
	singular matrices differently.
	*/

	sensors := place(20, n, func(p []float64) float64 {
		return mat.Cond(innerProducts(x, p, yharm), 2)
	})
	recs, errsW, condsW, masksW := steps(x, f, yharm, sensors)

	/*{md}
	The bars at 0, 1 and 2 are for the three methods above. Those from 5 to 9 are the five
	lowest errors, and the five lowest condition numbers, from the random trials. They are
	sorted separately, so the two bars at each position may be from different trials.
	The red bar is for the comparison method with all of its sensors.
	*/

	slices.Sort(errs)
	slices.Sort(conds)
	summary := func(title string, methods, trials []float64, compare float64) *plot.Plot {
		v := make([]float64, 13)
		copy(v, methods)
		copy(v[5:], trials[:5])
		w := make([]float64, 13)
		w[12] = compare
		p := barPlot(title, v, gray, 30)
		p.Add(bars(w, red, 30))
		return p
	}
	last := len(sensors) - 1
	img = vgimg.New(20*vg.Centimeter, 16*vg.Centimeter)
	drawAligned(draw.New(img),
		summary("log(error+1)",
			logs([]float64{errMax, errBoth, errAll}, 1), logs(errs, 1), math.Log(errsW[last]+1)),
		summary("log(condition number)",
			logs([]float64{condMax, condBoth, condAll}, 0), logs(conds, 0), math.Log(condsW[last])),
	)
	show.PNG(img.Image(), "", "")

	img = vgimg.New(24*vg.Centimeter, 20*vg.Centimeter)
	drawTiles(draw.New(img), 1,
		barPlot("log(condition number)", logs(condsW, 0), gray, 20),
		barPlot("log(error+1)", logs(errsW, 1), gray, 20),
		sensorMap(masksW),
	)
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum does not provide 3D plots, so the axes are drawn by a plotter in the helper
	code below, and the lines are projected onto the plane of the plot. There is no
	perspective, unlike in Matplotlib's 3D plots.

	The reconstructions from each number of sensors are on the left, and those from ten
	or more are on the right. The function itself is at the front of both.
	*/

	img = vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	drawTiles(draw.New(img), 2,
		stepsPlot(x, f, recs, 1),
		stepsPlot(x, f, recs.Slice(9, 20, 0, n), 10),
	)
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

// localExtrema returns the positions of the maxima and minima in v, except at its
// ends.
func localExtrema(v []float64) []int {
	var at []int
	for i := 1; i < len(v)-1; i++ {
		if (v[i] > v[i-1] && v[i] > v[i+1]) || (v[i] < v[i-1] && v[i] < v[i+1]) {
			at = append(at, i)
		}
	}
	return at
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

// place chooses n sensors from the given number of positions. Each is put where it
// gives the lowest score when added to those already chosen.
func place(n, positions int, score func(p []float64) float64) (sensors []int) {
	p := make([]float64, positions)
	for range n {
		best, low := -1, math.Inf(1)
		for i := range p {
			if p[i] != 0 {
				continue
			}
			p[i] = 1
			s := score(p)
			p[i] = 0
			if best < 0 || s < low {
				best, low = i, s
			}
		}
		p[best] = 1
		sensors = append(sensors, best)
	}
	return sensors
}

// steps returns the reconstructions made with the first sensor, the first two
// sensors, and so on, in the rows of recs. It also returns the errors and condition
// numbers, and a matrix with rows that are the masks for the sensors.
func steps(x, f []float64, modes *mat.Dense, sensors []int) (recs *mat.Dense, errs, conds []float64, masks *mat.Dense) {
	recs = mat.NewDense(len(sensors), len(x), nil)
	masks = mat.NewDense(len(sensors), len(x), nil)
	for i := range sensors {
		p := mask(len(x), sensors[:i+1])
		rec, dist, cond := reconstruct(x, f, p, modes)
		recs.SetRow(i, rec)
		masks.SetRow(i, p)
		errs = append(errs, dist)
		conds = append(conds, cond)
	}
	return recs, errs, conds, masks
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

// comparison returns a plot of f in red and its reconstruction in black.
func comparison(x, f, rec []float64) *plot.Plot {
	p := plot.New()
	p.Add(line(slicesToXYs(x, f), red, 1.5), line(slicesToXYs(x, rec), color.Black, 1.5))
	return p
}

// logs returns the natural logarithms of the values in v after adding offset.
func logs(v []float64, offset float64) []float64 {
	dst := make([]float64, len(v))
	for i, v := range v {
		dst[i] = math.Log(v + offset)
	}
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

// sensorMap returns a plot with a row for each row of masks, starting at the
// bottom, that is black where the mask is one.
func sensorMap(masks mat.Matrix) *plot.Plot {
	var neg mat.Dense
	neg.Scale(-1, masks)
	return heatMap(&neg)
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

// stepsPlot returns a plot of the rows of recs, which are reconstructions of f, with
// f itself at the front. The first row was made with the given number of sensors.
func stepsPlot(x, f []float64, recs mat.Matrix, first int) *plot.Plot {
	r, _ := recs.Dims()
	v := view{
		min:  [3]float64{x[0], 0, min(mat.Min(recs), floats.Min(f))},
		max:  [3]float64{x[len(x)-1], 25, max(mat.Max(recs), floats.Max(f))},
		azim: 120, elev: 30,
	}
	at := func(t float64, z []float64) *plotter.Line {
		xy := make(plotter.XYs, len(x))
		for i, x := range x {
			xy[i] = v.at([3]float64{x, t, z[i]})
		}
		return line(xy, color.Black, 1)
	}
	p := plot.New()
	p.HideAxes()
	p.Add(frame{v})
	for i := range r {
		p.Add(at(float64(first+i), mat.Row(nil, i, recs)))
	}
	p.Add(at(25, f))
	return p
}

// view is a projection onto the plane of a plot of the box with corners min and
// max. The box is drawn as a cube with sides of length one centered on the
// origin, seen from a great distance. The azimuth and elevation of the viewer
// are in degrees and are measured as they are by Matplotlib.
type view struct {
	min, max   [3]float64
	azim, elev float64
}

// project returns the position of pt in the plane of the plot, and its distance
// from the center of the box towards the viewer.
func (v view) project(pt [3]float64) (at plotter.XY, near float64) {
	for i := range pt {
		pt[i] = (pt[i]-v.min[i])/(v.max[i]-v.min[i]) - 0.5
	}
	sinA, cosA := math.Sincos(v.azim * math.Pi / 180)
	sinE, cosE := math.Sincos(v.elev * math.Pi / 180)
	out := pt[0]*cosA + pt[1]*sinA
	at.X = pt[1]*cosA - pt[0]*sinA
	at.Y = pt[2]*cosE - out*sinE
	return at, out*cosE + pt[2]*sinE
}

// at returns the position of pt in the plane of the plot.
func (v view) at(pt [3]float64) plotter.XY {
	xy, _ := v.project(pt)
	return xy
}

// frame is a plotter that draws the axes of a view, with grid lines on the three
// sides of the box that are farthest from the viewer.
type frame struct {
	view
}

var (
	_ plot.Plotter    = frame{}
	_ plot.DataRanger = frame{}
)

func (f frame) Plot(c draw.Canvas, p *plot.Plot) {
	trX, trY := p.Transforms(&c)
	point := func(pt [3]float64) vg.Point {
		at, _ := f.project(pt)
		return vg.Point{X: trX(at.X), Y: trY(at.Y)}
	}

	// Find the sides that are nearest to and farthest from the viewer.
	near, far := f.max, f.min
	for i := range near {
		pt := f.min
		_, low := f.project(pt)
		pt[i] = f.max[i]
		_, high := f.project(pt)
		if high < low {
			near[i], far[i] = far[i], near[i]
		}
	}

	grid := draw.LineStyle{Color: color.Gray{Y: 200}, Width: vg.Points(0.5)}
	edge := draw.LineStyle{Color: color.Black, Width: vg.Points(0.5)}
	for i := range f.min {
		// Label the edges at the bottom of the box nearest to the viewer,
		// and the vertical edge on the right.
		label := near
		label[2] = f.min[2]
		if i == 2 {
			label = near
			label[0] = far[0]
			other := near
			other[1] = far[1]
			if point(other).X > point(label).X {
				label = other
			}
		}
		from, to := label, label
		from[i], to[i] = f.min[i], f.max[i]

		// Draw grid lines at the ticks and at the edges of the sides.
		lines := []plot.Tick{{Value: f.min[i]}, {Value: f.max[i]}}
		for _, t := range (plot.DefaultTicks{}).Ticks(f.min[i], f.max[i]) {
			if !t.IsMinor() && f.min[i] <= t.Value && t.Value <= f.max[i] {
				lines = append(lines, t)
			}
		}
		for _, t := range lines {
			for j := range f.min {
				if j == i {
					continue
				}
				from, to := far, far
				from[i], to[i] = t.Value, t.Value
				from[j], to[j] = f.min[j], f.max[j]
				c.StrokeLine2(grid, point(from).X, point(from).Y, point(to).X, point(to).Y)
			}

			// Put the label outside the box.
			label[i] = t.Value
			at := point(label)
			style := p.X.Tick.Label
			if i == 2 {
				style.XAlign, style.YAlign = draw.XLeft, draw.YCenter
				at.X += vg.Points(5)
			} else {
				inside := label
				inside[1-i] = far[1-i]
				style.XAlign, style.YAlign = draw.XRight, draw.YTop
				gap := vg.Points(-4)
				if at.X > point(inside).X {
					style.XAlign = draw.XLeft
					gap = -gap
				}
				at.X += gap
				at.Y -= vg.Points(3)
			}
			c.FillText(style, at, t.Label)
		}
		c.StrokeLine2(edge, point(from).X, point(from).Y, point(to).X, point(to).Y)
	}
}

// DataRange returns a range that has room for the box and its labels.
func (f frame) DataRange() (xmin, xmax, ymin, ymax float64) {
	return -0.9, 0.9, -0.9, 0.9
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

var (
	gray = color.Gray{Y: 179}
	red  = color.RGBA{R: 255, A: 255}
)
