//go:generate bash -c "rm -f CH11_SEC05_1_Invariance*.png"
//go:generate gd -o CH11_SEC05_1_Invariance.md CH11_SEC05_1_Invariance.go

package main

import (
	"fmt"
	"image"
	"image/color"
	"log"
	"math"
	"slices"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/palette"
	"gonum.org/v1/plot/palette/moreland"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	// Rotation
	const (
		l = 20
		n = 100
	)
	x := floats.Span(make([]float64, n), -l, l)
	y := x

	xd := mat.NewDense(n*n, n, nil)
	for j := range n {
		xd.SetCol(j, spiral(x, y, float64(j+1)/10).RawMatrix().Data)
	}

	black := moreland.BlackBody()
	black.SetMax(1)
	last := spiral(x, y, n/10.0)
	p := heatMap(x, y, last, mat.Min(last), mat.Max(last), black.Palette(256))
	img := vgimg.New(14*vg.Centimeter, 14*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	u, s, v := thinSVD(xd)

	/*{md}
	The spiral only rotates, and each rotation of it is a sum of two images, one in
	proportion to the cosine of the angle and the other to its sine. It has just two
	modes, and the other singular values are zero apart from rounding errors. The third
	and fourth modes below are only noise, so they do not match those from the Python
	code. The signs of singular vectors are also arbitrary.
	*/

	p = plot.New()
	for i := range 4 {
		l := line(indexed(mat.Col(nil, i, v)), mplColors[i], 2)
		p.Add(l)
		p.Legend.Add(fmt.Sprintf("mode %d", i+1), l)
	}
	img = vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	show.PNG(valuesPlot(s), "", "")

	/*{md}
	Zero is the same shade of gray in each of the images of the modes. The images of the
	third and fourth modes, in the bottom row, look empty because almost all of each mode
	is in two pixels in the bottom left corner. The other pixels are not zero, but are
	hundreds of times smaller. This is an effect of rounding errors, not a feature of
	the spiral, and those from the Python code also have it.
	*/

	var modes []*plot.Plot
	for i := range 4 {
		mode := mat.NewDense(n, n, mat.Col(nil, i, u))
		limit := math.Max(-mat.Min(mode), mat.Max(mode))
		modes = append(modes, grayMap(x, y, mode, -limit, limit))
	}
	img = vgimg.New(24*vg.Centimeter, 24*vg.Centimeter)
	drawTiles(draw.New(img), 2, modes...)
	show.PNG(img.Image(), "", "")

	// The spiral, its magnitude and its fifth power
	uf := spiral(x, y, 0)
	var abs, fifth mat.Dense
	abs.Apply(func(_, _ int, v float64) float64 { return math.Abs(v) }, uf)
	fifth.Apply(func(_, _ int, v float64) float64 { return math.Pow(v, 5) }, uf)
	img = vgimg.New(24*vg.Centimeter, 8*vg.Centimeter)
	drawTiles(draw.New(img), 3,
		grayMap(x, y, uf, mat.Min(uf), mat.Max(uf)),
		grayMap(x, y, &abs, 0, mat.Max(&abs)),
		grayMap(x, y, &fifth, mat.Min(&fifth), mat.Max(&fifth)),
	)
	show.PNG(img.Image(), "", "")

	// Translation
	const (
		m = 41
		c = 3 // wave speed
	)
	x = floats.Span(make([]float64, 200), -l, l) // space
	t := floats.Span(make([]float64, m), 0, 10)  // time
	wave := mat.NewDense(len(x), m, nil)
	wave.Apply(func(i, j int, _ float64) float64 {
		d := x[i] + 15 - c*t[j]
		return math.Exp(-d * d)
	}, wave)

	/*{md}
	Gonum does not provide 3D plots, so the axes are drawn by a plotter in the helper
	code below, and the lines are projected onto the plane of the plot. There is no
	perspective, unlike in Matplotlib's 3D plots.
	*/

	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	waterfall(x, t, wave.T()).Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	/*{md}
	Unlike rotation, translation needs many modes.
	*/

	_, s, _ = thinSVD(wave)
	show.PNG(valuesPlot(s), "", "")
}

/*{md}
The code below is helper code only.
*/

// spiral returns a one-armed spiral wave, with a row for each y and a column for
// each x. Increasing the phase rotates it.
func spiral(x, y []float64, phase float64) *mat.Dense {
	z := mat.NewDense(len(y), len(x), nil)
	z.Apply(func(i, j int, _ float64) float64 {
		r := math.Hypot(x[j], y[i])
		angle := math.Atan2(y[i], x[j])
		return math.Tanh(r) * math.Cos(angle-r+phase) * math.Exp(-0.01*r*r)
	}, z)
	return z
}

// thinSVD returns the factors of a = u*diag(s)*vᵀ.
func thinSVD(a mat.Matrix) (u *mat.Dense, s []float64, v *mat.Dense) {
	var svd mat.SVD
	ok := svd.Factorize(a, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	u, v = new(mat.Dense), new(mat.Dense)
	svd.UTo(u)
	svd.VTo(v)
	return u, svd.Values(nil), v
}

// mplColors holds the first of Matplotlib's default colors.
var mplColors = []color.Color{
	color.RGBA{R: 31, G: 119, B: 180, A: 255},
	color.RGBA{R: 255, G: 127, B: 14, A: 255},
	color.RGBA{R: 44, G: 160, B: 44, A: 255},
	color.RGBA{R: 214, G: 39, B: 40, A: 255},
	color.RGBA{R: 148, G: 103, B: 189, A: 255},
}

// valuesPlot returns an image of the first 41 singular values in s as percentages
// of the sum of all of them, with linear and log scales.
func valuesPlot(s []float64) image.Image {
	const n = 41
	xy := indexed(percentages(s))
	xy = xy[:min(len(xy), n)]
	linear, logs := plot.New(), plot.New()
	linear.Y.Label.Text = "Singular Values"
	logs.Y.Label.Text = "Singular Values (log)"
	linear.Add(scatter(xy, color.Black, 4, draw.CircleGlyph{}))
	// Zero cannot be shown on a log scale.
	positive := slices.DeleteFunc(slices.Clone(xy), func(pt plotter.XY) bool { return pt.Y <= 0 })
	logs.Add(scatter(positive, color.Black, 4, draw.CircleGlyph{}))
	for _, p := range []*plot.Plot{linear, logs} {
		p.X.Min, p.X.Max = -1, n
	}
	wholeDecades(&logs.Y)
	img := vgimg.New(24*vg.Centimeter, 14*vg.Centimeter)
	drawAligned(draw.New(img), linear, logs)
	return img.Image()
}

// indexed returns the points with y-values y and x-values that are their indices.
func indexed(y []float64) plotter.XYs {
	xy := make(plotter.XYs, len(y))
	for i, v := range y {
		xy[i] = plotter.XY{X: float64(i), Y: v}
	}
	return xy
}

// percentages returns the values in s as percentages of their sum.
func percentages(s []float64) []float64 {
	return floats.ScaleTo(make([]float64, len(s)), 100/floats.Sum(s), s)
}

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

// wholeDecades sets the scale of a to a log scale that starts and ends at powers of
// ten. The range of a must be greater than zero.
func wholeDecades(a *plot.Axis) {
	a.Min = math.Pow(10, math.Floor(math.Log10(a.Min)))
	a.Max = math.Pow(10, math.Ceil(math.Log10(a.Max)))
	a.Scale = plot.LogScale{}
	a.Tick.Marker = powerTicks{}
}

// powerTicks places ticks at powers of ten. Only even powers are labeled when
// there are many.
type powerTicks struct{}

var _ plot.Ticker = powerTicks{}

func (powerTicks) Ticks(min, max float64) []plot.Tick {
	lo := int(math.Round(math.Log10(min)))
	hi := int(math.Round(math.Log10(max)))
	var ticks []plot.Tick
	for e := lo; e <= hi; e++ {
		t := plot.Tick{Value: math.Pow(10, float64(e))}
		if hi-lo < 5 || e%2 == 0 {
			t.Label = fmt.Sprintf("1e%+03d", e)
		}
		ticks = append(ticks, t)
	}
	return ticks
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

// grayMap returns a plot of z, without axes, in shades of gray from black at lo to
// white at hi.
func grayMap(x, y []float64, z *mat.Dense, lo, hi float64) *plot.Plot {
	grays := make(colorTable, 256)
	for i := range grays {
		grays[i] = color.Gray{Y: uint8(i)}
	}
	p := heatMap(x, y, z, lo, hi, grays)
	p.HideAxes()
	return p
}

type colorTable []color.Color

func (t colorTable) Colors() []color.Color { return t }

// heatMap returns a plot of the values in z, which has a row for each y and a
// column for each x. The first and last colors are for lo and hi, and no value may be
// outside that range.
func heatMap(x, y []float64, z *mat.Dense, lo, hi float64, colors palette.Palette) *plot.Plot {
	p := plot.New()
	h := plotter.NewHeatMap(grid{x: x, y: y, z: z}, colors)
	h.Min, h.Max = lo, hi
	h.Rasterized = true
	p.Add(h)
	return p
}

type grid struct {
	x, y []float64
	z    *mat.Dense
}

func (g grid) Dims() (c, r int)   { return len(g.x), len(g.y) }
func (g grid) Z(c, r int) float64 { return g.z.At(r, c) }
func (g grid) X(c int) float64    { return g.x[c] }
func (g grid) Y(r int) float64    { return g.y[r] }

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

// waterfall returns a plot of the rows of z, which has a row for each time and a
// column for each x, as lines in three dimensions.
func waterfall(x, t []float64, z mat.Matrix) *plot.Plot {
	v := view{
		min:  [3]float64{x[0], t[0], 0},
		max:  [3]float64{x[len(x)-1], t[len(t)-1], mat.Max(z)},
		azim: -70, elev: 70,
	}
	p := plot.New()
	p.HideAxes()
	p.Add(frame{v})
	for i, t := range t {
		xy := make(plotter.XYs, len(x))
		for j, x := range x {
			xy[j] = v.at([3]float64{x, t, z.At(i, j)})
		}
		p.Add(line(xy, color.Black, 0.75))
	}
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
