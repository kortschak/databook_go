//go:generate bash -c "rm -f CH04_SEC02_1_GradientDescent*.png"
//go:generate gd -o CH04_SEC02_1_GradientDescent.md CH04_SEC02_1_GradientDescent.go

package main

import (
	"cmp"
	"image"
	"image/color"
	"log"
	"math"
	"slices"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/interp"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/optimize"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	x := steps(-6, 0.5, 25)
	y := steps(-6, 0.5, 25)
	f0 := sample(x, y, func(x, y float64) float64 {
		return 1.5 - math.Exp(-0.03*(3*x*x+y*y))
	})
	f2 := sample(x, y, func(x, y float64) float64 {
		return 1.5 - 1.6*math.Exp(-0.05*(3*x*x+sq(y+3))) +
			0.5 - math.Exp(-0.1*(3*sq(x-3)+sq(y-3)))
	})
	df0x, df0y := gradient(f0)
	df2x, df2y := gradient(f2)

	/*{md}
	Gonum does not provide 3D plots, so the surfaces, their contours and the axes are
	drawn by plotters in the helper code below. There is no perspective, unlike in
	Matplotlib's 3D plots.
	*/

	gray := func(v float64) color.Color { return color.Gray{Y: uint8(255 * v)} }
	img := vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	var plots []*plot.Plot
	for _, f := range []grid{f0, f2} {
		p, _ := surfacePlot(f, -60, 30, gray, 7)
		plots = append(plots, p)
	}
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")

	img = vgimg.New(24*vg.Centimeter, 24*vg.Centimeter)
	plots = nil
	for _, f := range []grid{df0x, df2x, df0y, df2y} {
		p, _ := surfacePlot(f, -60, 30, gray, 0)
		plots = append(plots, p)
	}
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")

	// Gradient descent
	quad := func(x, y float64) float64 { return x*x + 3*y*y }
	descent := path{{3, 2, quad(3, 2)}} // Initial guess
	for len(descent) < 10 {
		last := descent[len(descent)-1]
		x, y := last[0], last[1]
		del := (x*x + 9*y*y) / (2*x*x + 54*y*y)
		x, y = (1-2*del)*x, (1-6*del)*y // update values
		descent = append(descent, [3]float64{x, y, quad(x, y)})
		if math.Abs(descent[len(descent)-1][2]-last[2]) < 1e-6 { // check convergence
			break
		}
	}

	red := color.RGBA{R: 255, A: 255}
	magenta := color.RGBA{R: 191, B: 191, A: 255}
	blue := color.RGBA{B: 255, A: 255}

	shade := func(float64) color.Color { return color.NRGBA{A: 77} }
	p, v := surfacePlot(sample(x, y, quad), -140, 40, shade, 8)
	addPath3D(p, v, descent, red)
	img = vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// Computing the gradient descent with a line search
	x = steps(-6, 0.1, 121)
	y = steps(-6, 0.1, 121)
	f := sample(x, y, func(x, y float64) float64 {
		return 1.5 - 1.6*math.Exp(-0.05*(3*sq(x+3)+sq(y+3))) +
			0.5 - math.Exp(-0.1*(3*sq(x-3)+sq(y-3)))
	})
	dfx, dfy := gradient(f)

	/*{md}
	SciPy's `RectBivariateSpline` interpolates the samples in Python. Gonum only
	provides splines in one dimension, but the same surface is obtained by using
	`interp.NotAKnotCubic` along `y` and then along `x`.

	`RectBivariateSpline` expects `x` to vary along the rows, but the Python code
	gives it matrices in which `x` varies along the columns. Its `x` and `y` are
	swapped as a result, and this is not a symmetric function, so its paths are not
	those of steepest descent. Here, the third path goes to the minimum at (-3,-3),
	but the path plotted by the Python code goes towards the other minimum.
	*/

	fInterp := newSpline(f)
	dfxInterp := newSpline(dfx)
	dfyInterp := newSpline(dfy)

	starts := [][2]float64{{4, 0}, {0, -5}, {-5, 2}}
	colors := []color.Color{red, magenta, blue}

	paths := make([]path, len(starts))
	for i, start := range starts {
		x, y := start[0], start[1]
		pa := path{{x, y, fInterp.at(x, y)}}
		for len(pa) < 10 {
			dfx, dfy := dfxInterp.at(x, y), dfyInterp.at(x, y)
			problem := optimize.Problem{
				Func: func(del []float64) float64 { return fInterp.at(x-del[0]*dfx, y-del[0]*dfy) },
			}
			res, err := optimize.Minimize(problem, []float64{0.2}, nil, &optimize.NelderMead{})
			if err != nil {
				log.Fatal(err)
			}
			x, y = x-res.X[0]*dfx, y-res.X[0]*dfy // update x, y, and f
			pa = append(pa, [3]float64{x, y, res.F})
			if math.Abs(res.F-pa[len(pa)-2][2]) < 1e-6 {
				break
			}
		}
		paths[i] = pa
	}

	contour, surface := drawPaths(f, paths, colors)
	show.PNG(contour, "", "")
	show.PNG(surface, "", "")

	// Alternating descent
	for i, start := range starts {
		x, y := start[0], start[1]
		pa := path{{x, y, fInterp.at(x, y)}}
		for range 2 {
			y = argMin(f.y, func(v float64) float64 { return fInterp.at(x, v) })
			pa = append(pa, [3]float64{x, y, fInterp.at(x, y)})
			x = argMin(f.x, func(v float64) float64 { return fInterp.at(v, y) })
			pa = append(pa, [3]float64{x, y, fInterp.at(x, y)})
		}
		paths[i] = pa
	}
	contour, surface = drawPaths(f, paths, colors)
	show.PNG(contour, "", "")
	show.PNG(surface, "", "")
}

/*{md}
The code below is helper code only.
*/

// steps returns n values separated by step, beginning with start.
func steps(start, step float64, n int) []float64 {
	s := make([]float64, n)
	for i := range s {
		s[i] = start + float64(i)*step
	}
	return s
}

// sample returns the values of f at each combination of x and y.
func sample(x, y []float64, f func(x, y float64) float64) grid {
	z := mat.NewDense(len(y), len(x), nil)
	z.Apply(func(i, j int, _ float64) float64 { return f(x[j], y[i]) }, z)
	return grid{x: x, y: y, z: z}
}

// grid is a function of two variables sampled at evenly spaced points. There is
// a row of z for each y and a column for each x.
type grid struct {
	x, y []float64
	z    *mat.Dense
}

func (g grid) Dims() (c, r int)   { return len(g.x), len(g.y) }
func (g grid) Z(c, r int) float64 { return g.z.At(r, c) }
func (g grid) X(c int) float64    { return g.x[c] }
func (g grid) Y(r int) float64    { return g.y[r] }

func sq(x float64) float64 { return x * x }

// gradient returns the derivatives of f with respect to x and y. Like NumPy's
// gradient function, it uses central differences except at the edges.
func gradient(f grid) (dx, dy grid) {
	dx = grid{x: f.x, y: f.y, z: mat.NewDense(len(f.y), len(f.x), nil)}
	dy = grid{x: f.x, y: f.y, z: mat.NewDense(len(f.y), len(f.x), nil)}
	for i := range f.y {
		for j := range f.x {
			lo, hi := max(j-1, 0), min(j+1, len(f.x)-1)
			dx.z.Set(i, j, (f.z.At(i, hi)-f.z.At(i, lo))/(f.x[hi]-f.x[lo]))
			lo, hi = max(i-1, 0), min(i+1, len(f.y)-1)
			dy.z.Set(i, j, (f.z.At(hi, j)-f.z.At(lo, j))/(f.y[hi]-f.y[lo]))
		}
	}
	return dx, dy
}

// surfacePlot returns a plot of f seen from the given azimuth and elevation, and
// the view that it uses. The colors are given by shade for heights from zero to
// one. The given number of contours are drawn on the bottom of the box.
func surfacePlot(f grid, azim, elev float64, shade func(float64) color.Color, contours int) (*plot.Plot, view) {
	lo, hi := mat.Min(f.z), mat.Max(f.z)
	pad := (hi - lo) / 20
	v := view{
		min:  [3]float64{f.x[0], f.y[0], lo - pad},
		max:  [3]float64{f.x[len(f.x)-1], f.y[len(f.y)-1], hi + pad},
		azim: azim, elev: elev,
	}
	p := plot.New()
	p.HideAxes()
	p.Add(frame{v}, floor{view: v, f: f, levels: contours}, surface{view: v, f: f, shade: shade})
	return p, v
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

// floor is a plotter that draws evenly spaced contours of f on the bottom of the
// box. Lower contours are darker.
type floor struct {
	view
	f      grid
	levels int
}

var _ plot.Plotter = floor{}

func (f floor) Plot(c draw.Canvas, p *plot.Plot) {
	trX, trY := p.Transforms(&c)
	lo, hi := mat.Min(f.f.z), mat.Max(f.f.z)
	for l := 1; l <= f.levels; l++ {
		frac := float64(l) / float64(f.levels+1)
		level := lo + frac*(hi-lo)
		style := draw.LineStyle{Color: color.Gray{Y: uint8(200 * frac)}, Width: vg.Points(0.75)}
		for i := range f.f.y[1:] {
			for j := range f.f.x[1:] {
				var ends []vg.Point
				for _, at := range f.crossings(i, j, level) {
					xy, _ := f.project([3]float64{at.X, at.Y, f.min[2]})
					ends = append(ends, vg.Point{X: trX(xy.X), Y: trY(xy.Y)})
				}
				for k := 0; k+1 < len(ends); k += 2 {
					c.StrokeLine2(style, ends[k].X, ends[k].Y, ends[k+1].X, ends[k+1].Y)
				}
			}
		}
	}
}

// crossings returns the points where the edges of the cell with its first corner
// at row i and column j cross level.
func (f floor) crossings(i, j int, level float64) plotter.XYs {
	corners := [][2]int{{i, j}, {i, j + 1}, {i + 1, j + 1}, {i + 1, j}}
	var at plotter.XYs
	for k, a := range corners {
		b := corners[(k+1)%len(corners)]
		za, zb := f.f.z.At(a[0], a[1]), f.f.z.At(b[0], b[1])
		if (za < level) == (zb < level) {
			continue
		}
		t := (level - za) / (zb - za)
		at = append(at, plotter.XY{
			X: f.f.x[a[1]] + t*(f.f.x[b[1]]-f.f.x[a[1]]),
			Y: f.f.y[a[0]] + t*(f.f.y[b[0]]-f.f.y[a[0]]),
		})
	}
	return at
}

// surface is a plotter that draws f as a surface made of four-sided patches,
// colored by the mean height of their corners.
type surface struct {
	view
	f     grid
	shade func(float64) color.Color
}

var _ plot.Plotter = surface{}

func (s surface) Plot(c draw.Canvas, p *plot.Plot) {
	trX, trY := p.Transforms(&c)
	lo, hi := mat.Min(s.f.z), mat.Max(s.f.z)

	type patch struct {
		corners []vg.Point
		near    float64
		color   color.Color
	}
	var patches []patch
	step := (len(s.f.x) + 49) / 50 // Use at most 50 patches in each direction.
	for i := 0; i+step < len(s.f.y); i += step {
		for j := 0; j+step < len(s.f.x); j += step {
			var pa patch
			var height float64
			for _, corner := range [][2]int{{i, j}, {i, j + step}, {i + step, j + step}, {i + step, j}} {
				z := s.f.z.At(corner[0], corner[1])
				at, near := s.project([3]float64{s.f.x[corner[1]], s.f.y[corner[0]], z})
				pa.corners = append(pa.corners, vg.Point{X: trX(at.X), Y: trY(at.Y)})
				pa.near += near
				height += z / 4
			}
			pa.color = s.shade((height - lo) / (hi - lo))
			patches = append(patches, pa)
		}
	}

	// Work towards the viewer so that nearer parts are drawn over farther parts.
	slices.SortFunc(patches, func(a, b patch) int { return cmp.Compare(a.near, b.near) })
	for _, pa := range patches {
		c.FillPolygon(pa.color, pa.corners)
		if _, _, _, a := pa.color.RGBA(); a == 0xffff {
			// Hide the gaps between patches.
			c.StrokeLines(draw.LineStyle{Color: pa.color, Width: vg.Points(0.5)}, append(pa.corners, pa.corners[0]))
		}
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

// path holds the x, y and f(x, y) of each step of a descent.
type path [][3]float64

// addPath3D adds pa to a plot made by surfacePlot.
func addPath3D(p *plot.Plot, v view, pa path, col color.Color) {
	xy := make(plotter.XYs, len(pa))
	for i, pt := range pa {
		xy[i], _ = v.project(pt)
	}
	addPath(p, xy, col)
}

// addPath adds the points in xy to p, joined by a dotted line.
func addPath(p *plot.Plot, xy plotter.XYs, col color.Color) {
	l, s, err := plotter.NewLinePoints(xy)
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Dashes = []vg.Length{1.5, 2}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: 3.5, Shape: draw.CircleGlyph{}}
	p.Add(l, s)
}

// spline is a surface that is a cubic spline along both x and y.
type spline struct {
	x    []float64
	cols []interp.NotAKnotCubic // The spline along y for each x.
}

func newSpline(f grid) spline {
	s := spline{x: f.x, cols: make([]interp.NotAKnotCubic, len(f.x))}
	for j := range s.cols {
		err := s.cols[j].Fit(f.y, mat.Col(nil, j, f.z))
		if err != nil {
			log.Fatal(err)
		}
	}
	return s
}

// at returns the height of the surface at x and y.
func (s spline) at(x, y float64) float64 {
	z := make([]float64, len(s.x))
	for j := range z {
		z[j] = s.cols[j].Predict(y)
	}
	var row interp.NotAKnotCubic
	err := row.Fit(s.x, z)
	if err != nil {
		log.Fatal(err)
	}
	return row.Predict(x)
}

// argMin returns the element of x for which f is smallest.
func argMin(x []float64, f func(float64) float64) float64 {
	v := make([]float64, len(x))
	for i, x := range x {
		v[i] = f(x)
	}
	return x[floats.MinIdx(v)]
}

// drawPaths draws the paths of descents of f over its contours, and over its
// surface.
func drawPaths(f grid, paths []path, colors []color.Color) (contour, surface image.Image) {
	p := plot.New()
	levels := steps(0.4, 0.15, 12) // The levels chosen by Matplotlib that are above the minimum.
	grays := make([]color.Color, len(levels))
	for i := range grays {
		grays[i] = color.Gray{Y: uint8(230 - 230*i/(len(grays)-1))}
	}
	p.Add(plotter.NewContour(f, levels, colorTable(grays)))
	for i, pa := range paths {
		xy := make(plotter.XYs, len(pa))
		for j, pt := range pa {
			xy[j] = plotter.XY{X: pt[0], Y: pt[1]}
		}
		addPath(p, xy, colors[i])
	}
	c := vgimg.New(18*vg.Centimeter, 12*vg.Centimeter)
	p.Draw(draw.New(c))
	contour = c.Image()

	shade := func(v float64) color.Color {
		return color.NRGBA{A: 128, R: uint8(255 * (1 - v)), G: uint8(255 * (1 - v)), B: uint8(255 * (1 - v))}
	}
	surf, v := surfacePlot(f, -100, 40, shade, 0)
	for i, pa := range paths {
		addPath3D(surf, v, pa, colors[i])
	}
	c = vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	surf.Draw(draw.New(c))
	surface = c.Image()

	return contour, surface
}

type colorTable []color.Color

func (t colorTable) Colors() []color.Color { return t }
