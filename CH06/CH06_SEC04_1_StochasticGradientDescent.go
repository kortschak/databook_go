//go:generate bash -c "rm -f CH06_SEC04_1_StochasticGradientDescent*.png"
//go:generate gd -o CH06_SEC04_1_StochasticGradientDescent.md CH06_SEC04_1_StochasticGradientDescent.go

package main

import (
	"cmp"
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"
	"slices"

	"github.com/kortschak/gd/show"
	"gonum.org/v1/gonum/interp"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	const (
		iterMax = 100
		h       = 0.1
		n       = 121 // Number of samples along each axis
		batch   = 10  // Number of rows and columns used in each step
		tau     = 1.5 // Learning rate
	)
	rnd := rand.New(rand.NewSource(1))

	xs := steps(-6, h, n)
	ys := steps(-6, h, n)
	f := sample(xs, ys, func(x, y float64) float64 {
		return 1.5 - 1.6*math.Exp(-0.05*(3*sq(x+3)+sq(y+3))) +
			0.5 - math.Exp(-0.1*(3*sq(x-3)+sq(y-3)))
	})
	dfx, dfy := gradient(f)

	/*{md}
	Each step uses only the samples in ten rows and ten columns, chosen at random,
	to approximate the function and its gradient. Gonum does not provide
	interpolation in two dimensions, but the same surface as SciPy's `interp2d` is
	obtained by using `interp.PiecewiseLinear` along `y` and then along `x`. Both
	hold the value constant outside the chosen rows and columns.

	The Python code chooses new rows and columns for each step, but does not use
	them to choose new values. The values from the first choice are placed at the
	positions of the later ones, so the surface is distorted, and differently in each
	step. It also exchanges the positions of the rows and columns. Here, the values
	always belong to their positions, so the points are not the same as those plotted
	by the Python code. They are scattered less, and end closer to the minima.
	*/

	starts := [][2]float64{{4, 0}, {0, -5}, {-5, 2}}
	paths := make([]path, len(starts))
	for i, start := range starts {
		x, y := start[0], start[1]
		var pa path
		for j := 0; ; j++ {
			rows, cols := subset(rnd, n, batch), subset(rnd, n, batch)
			pa = append(pa, [3]float64{x, y, interpolate(f, rows, cols, x, y)})
			if j > 0 && math.Abs(pa[j][2]-pa[j-1][2]) < 1e-6 { // check convergence
				fmt.Printf("Converged after %d iterations\n", j)
				break
			}
			if j == iterMax {
				fmt.Printf("Failed to converge after %d iterations\n", j)
				break
			}
			// update x and y
			x, y = x-tau*interpolate(dfx, rows, cols, x, y), y-tau*interpolate(dfy, rows, cols, x, y)
		}
		paths[i] = pa
	}

	colors := []color.NRGBA{
		{R: 31, G: 119, B: 180, A: 255},
		{R: 255, G: 127, B: 14, A: 255},
		{R: 44, G: 160, B: 44, A: 255},
	}

	p := plot.New()
	levels := steps(0.6, 0.2, 7) // The levels chosen by Matplotlib that are above the minimum.
	p.Add(plotter.NewContour(f, levels, nil))
	for i, pa := range paths {
		xy := make(plotter.XYs, len(pa))
		for j, pt := range pa {
			xy[j] = plotter.XY{X: pt[0], Y: pt[1]}
		}
		p.Add(scatter(xy, colors[i], 3, draw.CircleGlyph{}))
	}
	img := vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum does not provide 3D plots, so the surface and the axes are drawn by
	plotters in the helper code below. There is no perspective, unlike in
	Matplotlib's 3D plots. The heights of the points are from the approximation used
	in each step, so many are not on the surface. As in the Python code, they are
	raised by 0.1.
	*/

	shade := func(v float64) color.Color {
		c := uint8(255 * (1 - v))
		return color.NRGBA{R: c, G: c, B: c, A: 77}
	}
	p, look := surfacePlot(f, -100, 40, shade, 0)
	for i, pa := range paths {
		xy := make(plotter.XYs, len(pa))
		for j, pt := range pa {
			pt[2] += 0.1
			xy[j], _ = look.project(pt)
		}
		col := colors[i]
		col.A = 153
		p.Add(scatter(xy, col, 4, draw.CircleGlyph{}))
	}
	img = vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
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

func (g grid) Dims() (c, r int) { return len(g.x), len(g.y) }

func (g grid) Z(c, r int) float64 { return g.z.At(r, c) }

func (g grid) X(c int) float64 { return g.x[c] }

func (g grid) Y(r int) float64 { return g.y[r] }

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

// path holds the x, y and f(x, y) of each step of a descent.
type path [][3]float64

// subset returns k of the integers from zero up to n-1, chosen at random, in
// increasing order.
func subset(rnd *rand.Rand, n, k int) []int {
	s := rnd.Perm(n)[:k]
	slices.Sort(s)
	return s
}

// interpolate returns the height at x and y of the surface that is linear in
// each direction between the samples in the given rows and columns of f.
func interpolate(f grid, rows, cols []int, x, y float64) float64 {
	xs := make([]float64, len(cols))
	ys := make([]float64, len(rows))
	for i, r := range rows {
		ys[i] = f.y[r]
	}
	atY := make([]float64, len(cols))
	for j, c := range cols {
		xs[j] = f.x[c]
		z := make([]float64, len(rows))
		for i, r := range rows {
			z[i] = f.z.At(r, c)
		}
		atY[j] = linear(ys, z, y)
	}
	return linear(xs, atY, x)
}

// linear returns the value at t of the lines joining the points in x and y.
func linear(x, y []float64, t float64) float64 {
	var pl interp.PiecewiseLinear
	err := pl.Fit(x, y)
	if err != nil {
		log.Fatal(err)
	}
	return pl.Predict(t)
}

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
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
