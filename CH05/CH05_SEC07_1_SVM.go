//go:generate bash -c "rm -f CH05_SEC07_1_SVM*.png"
//go:generate gd -o CH05_SEC07_1_SVM.md CH05_SEC07_1_SVM.go

package main

import (
	"bufio"
	"cmp"
	"compress/zlib"
	"encoding/binary"
	"fmt"
	"image/color"
	"io"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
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
	const n = 300 // Training set size
	rnd := rand.New(rand.NewSource(1))

	a := parabola(rnd, n, -1.5, -7, 1)
	b := parabola(rnd, n, 1.5, 7, -1)
	p := plot.New()
	p.Add(scatter(a, green, 3.5, outlined{}), scatter(b, magenta, 3.5, outlined{}))
	img := vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum does not provide 3D plots, so the axes are drawn by a plotter in the
	helper code below and the points are projected onto the plane of the plot. There
	is no perspective, unlike in Matplotlib's 3D plots.
	*/

	z := func(x, y float64) float64 { return x * x * y }
	clouds := []cloud{lift(a, z, green), lift(b, z, magenta)}
	look := around(-135, 20, clouds...)
	p = plot.New()
	p.HideAxes()
	p.Add(frame{look}, points3(look, 3.5, outlined{}, clouds...))
	img = vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// A ring and its center are separated by a plane after adding a third
	// dimension, and so by a circle in the original two
	outer := ring(rnd, n, 7)
	inner := ellipse(rnd, n, plotter.XY{}, plotter.XY{X: 1, Y: 1})
	const (
		base  = 40 // Raise the points to leave room for the originals
		plane = 54
	)
	z = func(x, y float64) float64 { return base + x*x + y*y }
	flat := func(x, y float64) float64 { return 0 }
	raised := []cloud{lift(outer, z, green), lift(inner, z, magenta)}
	originals := []cloud{
		lift(outer, flat, color.RGBA{R: 179, G: 255, B: 179, A: 255}),
		lift(inner, flat, color.RGBA{R: 240, G: 194, B: 224, A: 255}),
	}
	corners := [][3]float64{{-10, -10, plane}, {-10, 10, plane}, {10, 10, plane}, {10, -10, plane}}
	var circle [][3]float64
	for _, theta := range floats.Span(make([]float64, 100), 0, 2*math.Pi) {
		sin, cos := math.Sincos(theta)
		r := math.Sqrt(plane - base)
		circle = append(circle, [3]float64{r * cos, r * sin, 0})
	}

	look = around(-135, 20, slices.Concat(raised, originals, []cloud{{pts: corners}})...)
	p = plot.New()
	p.HideAxes()
	p.Add(frame{look}, points3(look, 3.5, outlined{}, originals...), outline3(look, circle, nil, 1.5))
	p.Add(points3(look, 3.5, outlined{}, above(raised[0], plane, false), above(raised[1], plane, false)))
	p.Add(outline3(look, corners, color.NRGBA{R: 128, G: 128, B: 128, A: 100}, 0))
	p.Add(points3(look, 3.5, outlined{}, above(raised[0], plane, true), above(raised[1], plane, true)))
	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// Classify dogs vs. cats
	dogWave := readPixels("../DATA/dogData_w.mat", "dog_wave")
	catWave := readPixels("../DATA/catData_w.mat", "cat_wave")
	_, v := centeredSVD(dogWave, catWave)
	var features []int
	for j := 1; j <= 20; j++ {
		features = append(features, j)
	}
	train, test := trainTest(v, features...)
	label, truth := signs(60), signs(20)

	/*{md}
	Gonum does not provide support vector machines, so one is in the helper code
	below. It solves the same problem as scikit-learn's `SVC`.

	The loadings are small, so the kernel is nearly constant with this value of
	`gamma`. All of the training images are support vectors as a result.
	*/

	gamma := 1 / float64(len(features)) // This is scikit-learn's gamma='auto'
	fit := func(x *mat.Dense, class []float64) func(*mat.Dense) []float64 {
		return fitSVM(x, class, 1, gamma).predict
	}
	fmt.Printf("Test error: %.1f%%\n", percentWrong(fit(train, label)(test), truth))
	fmt.Printf("Cross-validation error: %.1f%%\n", crossValidationError(train, label, 2, 10, fit)) // average error over all iterations
}

/*{md}
The code below is helper code only.
*/

// parabola returns n points scattered about a parabola with its turning point at
// x, y. It opens upwards if sign is one and downwards if it is minus one.
func parabola(rnd *rand.Rand, n int, x, y, sign float64) plotter.XYs {
	xy := make(plotter.XYs, n)
	for i := range xy {
		dx := 1.5 * rnd.NormFloat64()
		xy[i] = plotter.XY{X: x + dx, Y: y + sign*dx*dx + 1.2*rnd.NormFloat64()}
	}
	return xy
}

var (
	green   = color.RGBA{G: 255, B: 51, A: 255}
	magenta = color.RGBA{R: 230, B: 255, A: 255}
)

// outlined is a glyph that is a filled circle with a black edge.
type outlined struct{}

var _ draw.GlyphDrawer = outlined{}

func (outlined) DrawGlyph(c *draw.Canvas, sty draw.GlyphStyle, pt vg.Point) {
	c.SetColor(sty.Color)
	draw.CircleGlyph{}.DrawGlyph(c, sty, pt)
	sty.Color = color.Black
	draw.RingGlyph{}.DrawGlyph(c, sty, pt)
}

// lift returns xy as points in three dimensions with heights given by z.
func lift(xy plotter.XYs, z func(x, y float64) float64, col color.Color) cloud {
	c := cloud{color: col}
	for _, p := range xy {
		c.pts = append(c.pts, [3]float64{p.X, p.Y, z(p.X, p.Y)})
	}
	return c
}

// cloud is a set of points in three dimensions that have the same color.
type cloud struct {
	pts   [][3]float64
	color color.Color
}

// around returns a view with a box that has room for all the points in clouds.
func around(azim, elev float64, clouds ...cloud) view {
	v := view{azim: azim, elev: elev}
	for i := range v.min {
		lo, hi := math.Inf(1), math.Inf(-1)
		for _, c := range clouds {
			for _, pt := range c.pts {
				lo, hi = min(lo, pt[i]), max(hi, pt[i])
			}
		}
		pad := (hi - lo) / 20
		v.min[i], v.max[i] = lo-pad, hi+pad
	}
	return v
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

// points3 returns a plotter of the points in clouds that draws nearer points
// over farther points.
func points3(v view, radius vg.Length, glyph draw.GlyphDrawer, clouds ...cloud) *plotter.Scatter {
	type point struct {
		at    plotter.XY
		near  float64
		color color.Color
	}
	var pts []point
	for _, c := range clouds {
		for _, pt := range c.pts {
			at, near := v.project(pt)
			pts = append(pts, point{at: at, near: near, color: c.color})
		}
	}
	slices.SortFunc(pts, func(a, b point) int { return cmp.Compare(a.near, b.near) })
	xy := make(plotter.XYs, len(pts))
	for i, pt := range pts {
		xy[i] = pt.at
	}
	s := scatter(xy, color.Black, radius, glyph)
	s.GlyphStyleFunc = func(i int) draw.GlyphStyle {
		return draw.GlyphStyle{Color: pts[i].color, Radius: radius, Shape: glyph}
	}
	return s
}

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

// ring returns n points scattered about a circle with the given radius.
func ring(rnd *rand.Rand, n int, radius float64) plotter.XYs {
	xy := make(plotter.XYs, n)
	for i := range xy {
		r := radius + rnd.NormFloat64()
		sin, cos := math.Sincos(2 * math.Pi * rnd.NormFloat64())
		xy[i] = plotter.XY{X: r * cos, Y: r * sin}
	}
	return xy
}

// ellipse returns n normally distributed points with the given center and
// standard deviations.
func ellipse(rnd *rand.Rand, n int, center, sigma plotter.XY) plotter.XYs {
	xy := make(plotter.XYs, n)
	for i := range xy {
		xy[i] = plotter.XY{X: center.X + sigma.X*rnd.NormFloat64(), Y: center.Y + sigma.Y*rnd.NormFloat64()}
	}
	return xy
}

// outline3 returns a plotter of the polygon with corners at pts, without an edge
// if width is zero.
func outline3(v view, pts [][3]float64, fill color.Color, width vg.Length) *plotter.Polygon {
	xy := make(plotter.XYs, len(pts))
	for i, pt := range pts {
		xy[i], _ = v.project(pt)
	}
	p, err := plotter.NewPolygon(xy)
	if err != nil {
		log.Fatal(err)
	}
	p.Color = fill
	p.LineStyle.Width = width
	return p
}

// above returns the points in c that are higher than z if want is true, or that
// are not if it is false.
func above(c cloud, z float64, want bool) cloud {
	dst := cloud{color: c.color}
	for _, pt := range c.pts {
		if pt[2] > z == want {
			dst.pts = append(dst.pts, pt)
		}
	}
	return dst
}

// readPixels returns the named matrix of bytes in the MAT-file at path. Each
// column is an image.
func readPixels(path, name string) *mat.Dense {
	const miUINT8 = 2
	rows, cols, data := readMAT(filepath.FromSlash(path), name, miUINT8)
	dst := mat.NewDense(rows, cols, nil)
	for i, v := range data {
		dst.Set(i%rows, i/rows, float64(v))
	}
	return dst
}

// readMAT returns the dimensions and column-major elements of the named matrix
// in the MATLAB 5 MAT-file at path. The elements are the little-endian bytes of
// the values, which must be stored as the given type.
func readMAT(path, name string, typ uint32) (rows, cols int, data []byte) {
	const (
		headerLen    = 128
		miMATRIX     = 14
		miCOMPRESSED = 15
	)

	f, err := os.Open(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	r := bufio.NewReader(f)
	_, err = r.Discard(headerLen)
	if err != nil {
		log.Fatal(err)
	}

	for {
		var tag struct{ Type, Len uint32 }
		err := binary.Read(r, binary.LittleEndian, &tag)
		if err == io.EOF {
			log.Fatalf("no variable %s in %s", name, path)
		}
		if err != nil {
			log.Fatal(err)
		}
		variable := io.LimitReader(r, int64(tag.Len))
		elem := variable
		if tag.Type == miCOMPRESSED {
			elem, err = zlib.NewReader(variable)
			if err != nil {
				log.Fatal(err)
			}
			err = binary.Read(elem, binary.LittleEndian, &tag)
			if err != nil {
				log.Fatal(err)
			}
		}
		if tag.Type != miMATRIX {
			log.Fatalf("unexpected element type %d in %s", tag.Type, path)
		}

		readElement(elem) // Array flags.
		_, dims := readElement(elem)
		_, gotName := readElement(elem)
		if string(gotName) == name {
			gotType, data := readElement(elem)
			if gotType != typ || len(dims) != 8 {
				log.Fatalf("%s is not a matrix with element type %d", name, typ)
			}
			rows := int(binary.LittleEndian.Uint32(dims[:4]))
			cols := int(binary.LittleEndian.Uint32(dims[4:]))
			return rows, cols, data
		}

		_, err = io.Copy(io.Discard, variable)
		if err != nil {
			log.Fatal(err)
		}
	}
}

// readElement returns the type and data of the next MAT-file data element.
func readElement(r io.Reader) (typ uint32, data []byte) {
	var tag [8]byte
	_, err := io.ReadFull(r, tag[:])
	if err != nil {
		log.Fatal(err)
	}
	typ = binary.LittleEndian.Uint32(tag[:4])
	if n := typ >> 16; n != 0 {
		// Elements of up to four bytes are held in the tag.
		return typ & 0xffff, tag[4 : 4+n]
	}
	n := int(binary.LittleEndian.Uint32(tag[4:]))
	data = make([]byte, (n+7)/8*8) // Elements are padded to eight bytes.
	_, err = io.ReadFull(r, data)
	if err != nil {
		log.Fatal(err)
	}
	return typ, data[:n]
}

// centeredSVD returns the decomposition of the matrix with the columns of a
// followed by those of b, after subtracting the mean of all its elements.
func centeredSVD(a, b mat.Matrix) (u, v *mat.Dense) {
	var x mat.Dense
	x.Augment(a, b)
	r, c := x.Dims()
	mean := mat.Sum(&x) / float64(r*c)
	x.Apply(func(_, _ int, v float64) float64 { return v - mean }, &x)
	u, _, v = thinSVD(&x)
	return u, v
}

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

// trainTest returns the given columns of the rows of v for the first 60 dogs and
// 60 cats, and for the remaining 20 of each. The dogs are the first 80 rows.
func trainTest(v *mat.Dense, cols ...int) (train, test *mat.Dense) {
	train = mat.NewDense(120, len(cols), nil)
	test = mat.NewDense(40, len(cols), nil)
	for j, c := range cols {
		for i := range 60 {
			train.Set(i, j, v.At(i, c))
			train.Set(60+i, j, v.At(80+i, c))
		}
		for i := range 20 {
			test.Set(i, j, v.At(60+i, c))
			test.Set(20+i, j, v.At(140+i, c))
		}
	}
	return train, test
}

// signs returns n ones followed by n minus ones, the labels for dogs and cats.
func signs(n int) []float64 {
	s := make([]float64, 2*n)
	for i := range s {
		s[i] = 1
		if i >= n {
			s[i] = -1
		}
	}
	return s
}

// svm is a support vector machine with a radial basis function kernel.
type svm struct {
	x       *mat.Dense
	weights []float64 // The multiplier of each row of x times its class.
	bias    float64
	gamma   float64
}

// fitSVM returns the support vector machine that separates the rows of x with
// classes that are one or minus one. The multipliers of the rows are limited to
// c. The problem solved is that solved by scikit-learn's SVC.
//
// It uses sequential minimal optimization, which adjusts two multipliers at each
// step so that the sum of the weights remains zero. The two chosen are those
// that are farthest from meeting the conditions for a solution, which is simpler
// than the choice made by the library that scikit-learn uses but takes more steps.
func fitSVM(x *mat.Dense, class []float64, c, gamma float64) svm {
	const (
		tol     = 1e-9
		maxIter = 1000000
	)
	n := len(class)
	kern := mat.NewSymDense(n, nil)
	for i := range n {
		for j := range i + 1 {
			kern.SetSym(i, j, rbf(x.RawRowView(i), x.RawRowView(j), gamma))
		}
	}

	// The weight of a row must be between lower and upper.
	lower, upper := make([]float64, n), make([]float64, n)
	for i, y := range class {
		lower[i], upper[i] = min(0, y*c), max(0, y*c)
	}
	m := svm{x: x, weights: make([]float64, n), gamma: gamma}
	resid := slices.Clone(class) // class - kern*weights
	for range maxIter {
		up, down := -1, -1
		for i, r := range resid {
			if m.weights[i] < upper[i] && (up < 0 || r > resid[up]) {
				up = i
			}
			if m.weights[i] > lower[i] && (down < 0 || r < resid[down]) {
				down = i
			}
		}
		gap := resid[up] - resid[down]
		if gap < tol {
			m.bias = (resid[up] + resid[down]) / 2
			return m
		}
		step := gap / (kern.At(up, up) + kern.At(down, down) - 2*kern.At(up, down))
		roomUp, roomDown := upper[up]-m.weights[up], m.weights[down]-lower[down]
		step = min(step, roomUp, roomDown)
		m.weights[up] += step
		m.weights[down] -= step
		// Make sure that rounding does not leave a weight next to its limit.
		if step == roomUp {
			m.weights[up] = upper[up]
		}
		if step == roomDown {
			m.weights[down] = lower[down]
		}
		for i := range resid {
			resid[i] -= step * (kern.At(i, up) - kern.At(i, down))
		}
	}
	log.Fatalf("no support vector machine found after %d iterations", maxIter)
	return svm{}
}

// decision returns a value for pt that is positive if its class is one.
func (m svm) decision(pt []float64) float64 {
	sum := m.bias
	for i, w := range m.weights {
		sum += w * rbf(m.x.RawRowView(i), pt, m.gamma)
	}
	return sum
}

// predict returns the class, one or minus one, of each row of x.
func (m svm) predict(x *mat.Dense) []float64 {
	rows, _ := x.Dims()
	class := make([]float64, rows)
	for i := range class {
		class[i] = math.Copysign(1, m.decision(x.RawRowView(i)))
	}
	return class
}

func rbf(a, b []float64, gamma float64) float64 {
	d := floats.Distance(a, b, 2)
	return math.Exp(-gamma * d * d)
}

// percentWrong returns the percentage of the elements of class that are not the
// same in truth.
func percentWrong(class, truth []float64) float64 {
	var n int
	for i, c := range class {
		if c != truth[i] {
			n++
		}
	}
	return 100 * float64(n) / float64(len(class))
}

// crossValidationError returns the percentage of rows of x given the wrong class
// when each of the given number of folds is left out of the training set. Each
// fold has the same number of consecutive rows from each class. The rows must be
// grouped by class, with a multiple of folds in each of the equal groups.
func crossValidationError[T comparable](x *mat.Dense, class []T, groups, folds int, fit func(x *mat.Dense, class []T) (predict func(*mat.Dense) []T)) float64 {
	rows, cols := x.Dims()
	size := rows / groups
	var wrong int
	for k := range folds {
		train, test := mat.NewDense(rows-rows/folds, cols, nil), mat.NewDense(rows/folds, cols, nil)
		var trainClass, testClass []T
		for i, c := range class {
			if i%size*folds/size == k {
				test.SetRow(len(testClass), x.RawRowView(i))
				testClass = append(testClass, c)
			} else {
				train.SetRow(len(trainClass), x.RawRowView(i))
				trainClass = append(trainClass, c)
			}
		}
		for i, c := range fit(train, trainClass)(test) {
			if c != testClass[i] {
				wrong++
			}
		}
	}
	return 100 * float64(wrong) / float64(rows)
}
