//go:generate bash -c "rm -f CH05_SEC08_1_Trees*.png"
//go:generate gd -o CH05_SEC08_1_Trees.md CH05_SEC08_1_Trees.go

package main

import (
	"bufio"
	"cmp"
	"compress/zlib"
	"encoding/binary"
	"encoding/csv"
	"fmt"
	"image/color"
	"io"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strconv"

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
	/*{md}
	Gonum does not provide decision trees or plots of them, so they are in the helper
	code below. The same method is used as in scikit-learn. If two divisions are
	equally good scikit-learn chooses one at random, but here the first is chosen.
	For the irises, petal length and petal width are equally good for the first
	division.
	*/

	meas := readFloats("../DATA/fisheriris.mat", "meas")
	species := repeated(3, 50) // setosa, versicolor and virginica
	names := []string{"sepal length", "sepal width", "petal length", "petal width"}

	fit := func(depth int) func(x *mat.Dense, class []int) func(*mat.Dense) []int {
		return func(x *mat.Dense, class []int) func(*mat.Dense) []int {
			_, features := x.Dims()
			return growTree(nil, x, class, slices.Max(class)+1, depth, features).predict
		}
	}
	tree := growTree(nil, meas, species, 3, 3, len(names))
	fmt.Printf("Cross-validation error: %.1f%%\n", crossValidationError(meas, species, 3, 10, fit(3)))
	img := vgimg.New(24*vg.Centimeter, 14*vg.Centimeter)
	treePlot(tree, names).Draw(draw.New(img))
	show.PNG(img.Image(), "", "Irises")

	/*{md}
	Gonum does not provide 3D plots, so the axes are drawn by a plotter in the
	helper code below and the points are projected onto the plane of the plot. There
	is no perspective, unlike in Matplotlib's 3D plots.
	*/

	img = vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	cloudPlot(3.5, outlined{},
		columns3(meas, 0, 50, [3]int{0, 1, 3}, green),     // setosa
		columns3(meas, 50, 100, [3]int{0, 1, 3}, magenta), // versicolor
		columns3(meas, 100, 150, [3]int{0, 1, 3}, orange), // virginica
	).Draw(draw.New(img))
	show.PNG(img.Image(), "", "Sepal length, sepal width and petal width")

	/*{md}
	Classify dogs and cats by their loadings on modes 1 to 20, counting from zero. The
	counts are of cats and then dogs. The signs of singular vectors are arbitrary, so
	thresholds may have the opposite sign and branches may be exchanged when compared
	with other software.
	*/

	dogWave := readPixels("../DATA/dogData_w.mat", "dog_wave")
	catWave := readPixels("../DATA/catData_w.mat", "cat_wave")
	_, v := centeredSVD(dogWave, catWave)
	var features []int
	names = nil
	for j := 1; j <= 20; j++ {
		features = append(features, j)
		names = append(names, fmt.Sprintf("mode %d", j))
	}
	train, _ := trainTest(v, features...)
	label := repeated(2, 60)
	for i := range label {
		label[i] = 1 - label[i] // zero for cats and one for dogs
	}
	tree = growTree(nil, train, label, 2, 2, len(features))
	fmt.Printf("Cross-validation error: %.1f%%\n", crossValidationError(train, label, 2, 10, fit(2)))
	img = vgimg.New(18*vg.Centimeter, 11*vg.Centimeter)
	treePlot(tree, names).Draw(draw.New(img))
	show.PNG(img.Image(), "", "Dogs and cats")

	/*{md}
	Find the importance of features in the census data for predicting whether a
	salary is more than 50K. Ten of the columns are tried at random for each division
	of the tree. The importances depend on these choices, so they change with the seed
	of the random source, as they do in scikit-learn.

	Each category, such as a marital status, is a separate column. The Python code
	plots the mean of the importances of the columns for a feature, so features with
	many categories seem unimportant. Here they are added, so the bars sum to one.
	The labels in the Python plot are also not in the order of its bars. For example,
	the bar with the label `workClass` is for `education_num`.
	*/

	numeric := []string{"age", "education_num", "capital_gain", "capital_loss", "hours_per_week"}
	categorical := []string{"workClass", "marital_status", "race", "sex"}
	adults := readCensus("../DATA/census1994.csv", numeric, categorical)
	rnd := rand.New(rand.NewSource(1))
	tree = growTree(rnd, adults.x, adults.rich, 2, math.MaxInt, 10)
	combined := make([]float64, len(numeric)+len(categorical))
	for j, v := range importances(tree, len(adults.column)) {
		combined[adults.column[j]] += v
	}
	p := barPlot(combined, mplBlue, 25)
	p.NominalX(slices.Concat(numeric, categorical)...)
	p.X.Tick.Label.Rotation = math.Pi / 4
	p.X.Tick.Label.XAlign = draw.XRight
	p.X.Tick.Label.YAlign = draw.YCenter
	img = vgimg.New(16*vg.Centimeter, 14*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// Splitting procedure
	p = irisPlot(meas, 2, 3)
	p.Add(
		dotted(plotter.XY{X: 2.35, Y: 0}, plotter.XY{X: 2.35, Y: 3}),
		dotted(plotter.XY{X: 2.35, Y: 1.75}, plotter.XY{X: 10, Y: 1.75}),
		dotted(plotter.XY{X: 4.95, Y: 0}, plotter.XY{X: 4.95, Y: 1.75}),
	)
	p.X.Min, p.X.Max = 0, 7
	p.Y.Min, p.Y.Max = 0, 3
	p.X.Label.Text, p.Y.Label.Text = "petal length", "petal width"
	img = vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	p = irisPlot(meas, 0, 1)
	p.X.Min, p.X.Max = 4, 8
	p.Y.Min, p.Y.Max = 2, 6
	p.X.Label.Text, p.Y.Label.Text = "sepal length", "sepal width"
	img = vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// readFloats returns the named matrix of floating point values in the MAT-file
// at path.
func readFloats(path, name string) *mat.Dense {
	const miDOUBLE = 9
	rows, cols, data := readMAT(filepath.FromSlash(path), name, miDOUBLE)
	dst := mat.NewDense(rows, cols, nil)
	for i := range rows * cols {
		dst.Set(i%rows, i/rows, math.Float64frombits(binary.LittleEndian.Uint64(data[8*i:])))
	}
	return dst
}

// repeated returns n copies of each of the integers from zero up to classes.
func repeated(classes, n int) []int {
	s := make([]int, classes*n)
	for i := range s {
		s[i] = i / n
	}
	return s
}

// node is a node in a decision tree that classifies points. It is a leaf if left
// and right are nil.
type node struct {
	counts      []int // The number of training points in each class.
	feature     int
	threshold   float64
	left, right *node // The nodes for values up to threshold, and above it.
}

// growTree returns the decision tree for the rows of x with the given classes,
// which are integers from zero up to classes. Nodes are divided until they have
// only one class, or are at the given depth. The best of the possible divisions
// using the given number of features is chosen. The features are tried in random
// order, or from first to last if rnd is nil, and the first is used if there are
// divisions that are equally good.
func growTree(rnd *rand.Rand, x *mat.Dense, class []int, classes, depth, features int) *node {
	idx := make([]int, len(class))
	for i := range idx {
		idx[i] = i
	}
	return grow(rnd, x, class, idx, classes, depth, features)
}

func grow(rnd *rand.Rand, x *mat.Dense, class, idx []int, classes, depth, features int) *node {
	n := &node{counts: make([]int, classes)}
	for _, i := range idx {
		n.counts[class[i]]++
	}
	if depth == 0 || slices.Max(n.counts) == len(idx) {
		return n
	}

	type value struct {
		v     float64
		class int
	}
	vals := make([]value, len(idx))
	_, cols := x.Dims()
	order := make([]int, cols)
	for j := range order {
		order[j] = j
	}
	if rnd != nil {
		order = rnd.Perm(cols)
	}
	best := math.Inf(-1)
	for tried, j := range order {
		if tried >= features && !math.IsInf(best, -1) {
			break
		}
		for k, i := range idx {
			vals[k] = value{v: x.At(i, j), class: class[i]}
		}
		slices.SortFunc(vals, func(a, b value) int { return cmp.Compare(a.v, b.v) })
		left, right := make([]int, classes), slices.Clone(n.counts)
		for k, v := range vals[:len(vals)-1] {
			left[v.class]++
			right[v.class]--
			next := vals[k+1].v
			if next == v.v {
				continue
			}
			// The Gini impurity is least when this is greatest.
			score := sumSquares(left)/float64(k+1) + sumSquares(right)/float64(len(vals)-k-1)
			if score > best {
				best = score
				n.feature, n.threshold = j, v.v+(next-v.v)/2
			}
		}
	}
	if math.IsInf(best, -1) {
		return n // All the points are the same.
	}

	var left, right []int
	for _, i := range idx {
		if x.At(i, n.feature) <= n.threshold {
			left = append(left, i)
		} else {
			right = append(right, i)
		}
	}
	n.left = grow(rnd, x, class, left, classes, depth-1, features)
	n.right = grow(rnd, x, class, right, classes, depth-1, features)
	return n
}

func sumSquares(counts []int) float64 {
	var sum float64
	for _, c := range counts {
		sum += float64(c) * float64(c)
	}
	return sum
}

// predict returns the most common class in the leaf reached by each row of x.
func (n *node) predict(x *mat.Dense) []int {
	rows, _ := x.Dims()
	class := make([]int, rows)
	for i := range class {
		at := n
		for at.left != nil {
			if x.At(i, at.feature) <= at.threshold {
				at = at.left
			} else {
				at = at.right
			}
		}
		class[i] = slices.Index(at.counts, slices.Max(at.counts))
	}
	return class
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

// treePlot returns a plot of the tree at root, using the given names for the
// features.
func treePlot(root *node, names []string) *plot.Plot {
	p := plot.New()
	p.HideAxes()
	p.Add(diagram{root: root, names: names})
	return p
}

// diagram is a plotter that draws a decision tree. The left branch of each node
// is the one for values up to its threshold.
type diagram struct {
	root  *node
	names []string
}

var (
	_ plot.Plotter    = diagram{}
	_ plot.DataRanger = diagram{}
)

func (d diagram) Plot(c draw.Canvas, p *plot.Plot) {
	trX, trY := p.Transforms(&c)
	text := p.X.Tick.Label
	text.XAlign, text.YAlign = draw.XCenter, draw.YCenter
	edge := draw.LineStyle{Color: color.Black, Width: vg.Points(0.75)}
	const halfWidth, halfHeight = 52, 28

	var leaves int
	// add draws a node after its branches, and returns its position.
	var add func(n *node, depth int) vg.Point
	add = func(n *node, depth int) vg.Point {
		at := vg.Point{Y: trY(float64(-depth))}
		label := fmt.Sprintf("gini = %.3g\nsamples = %d\nvalue = %v", n.gini(), n.samples(), n.counts)
		if n.left == nil {
			at.X = trX(float64(leaves))
			leaves++
		} else {
			left, right := add(n.left, depth+1), add(n.right, depth+1)
			at.X = (left.X + right.X) / 2
			c.StrokeLine2(edge, at.X, at.Y, left.X, left.Y+halfHeight)
			c.StrokeLine2(edge, at.X, at.Y, right.X, right.Y+halfHeight)
			label = fmt.Sprintf("%s ≤ %.3g\n%s", d.names[n.feature], n.threshold, label)
		}
		box := []vg.Point{
			{X: at.X - halfWidth, Y: at.Y - halfHeight}, {X: at.X + halfWidth, Y: at.Y - halfHeight},
			{X: at.X + halfWidth, Y: at.Y + halfHeight}, {X: at.X - halfWidth, Y: at.Y + halfHeight},
		}
		c.FillPolygon(classColor(n.counts), box)
		c.StrokeLines(edge, append(box, box[0]))
		c.FillText(text, at, label)
		return at
	}
	add(d.root, 0)
}

// DataRange returns a range that has room for the boxes around the nodes.
func (d diagram) DataRange() (xmin, xmax, ymin, ymax float64) {
	var walk func(n *node) (leaves, depth int)
	walk = func(n *node) (leaves, depth int) {
		if n.left == nil {
			return 1, 0
		}
		leftLeaves, leftDepth := walk(n.left)
		rightLeaves, rightDepth := walk(n.right)
		return leftLeaves + rightLeaves, 1 + max(leftDepth, rightDepth)
	}
	leaves, depth := walk(d.root)
	return -0.5, float64(leaves) - 0.5, -float64(depth) - 0.4, 0.4
}

// classColor returns the color for the most common class, which is paler if the
// other classes are nearly as common.
func classColor(counts []int) color.Color {
	colors := []color.NRGBA{{R: 229, G: 129, B: 57}, {R: 57, G: 157, B: 229}, {R: 129, G: 57, B: 229}}
	sorted := slices.Sorted(slices.Values(counts))
	most, next := sorted[len(sorted)-1], sorted[len(sorted)-2]
	col := colors[slices.Index(counts, most)]
	// Mix with white since the lines behind the box must not be seen.
	frac := float64(most-next) / float64(most)
	mix := func(v uint8) uint8 { return uint8(255 - frac*(255-float64(v))) }
	return color.RGBA{R: mix(col.R), G: mix(col.G), B: mix(col.B), A: 255}
}

func (n *node) samples() int {
	var sum int
	for _, c := range n.counts {
		sum += c
	}
	return sum
}

// gini returns the probability that two points taken at random from n, with
// replacement, are in different classes.
func (n *node) gini() float64 {
	s := float64(n.samples())
	return 1 - sumSquares(n.counts)/(s*s)
}

// cloudPlot returns a plot of the points in clouds from Matplotlib's default
// viewpoint.
func cloudPlot(radius vg.Length, glyph draw.GlyphDrawer, clouds ...cloud) *plot.Plot {
	v := around(-60, 30, clouds...)
	p := plot.New()
	p.HideAxes()
	p.Add(frame{v}, points3(v, radius, glyph, clouds...))
	return p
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

// outlined is a glyph that is a filled circle with a black edge.
type outlined struct{}

var _ draw.GlyphDrawer = outlined{}

func (outlined) DrawGlyph(c *draw.Canvas, sty draw.GlyphStyle, pt vg.Point) {
	c.SetColor(sty.Color)
	draw.CircleGlyph{}.DrawGlyph(c, sty, pt)
	sty.Color = color.Black
	draw.RingGlyph{}.DrawGlyph(c, sty, pt)
}

// columns3 returns a cloud of the points in rows from up to to of a, using the
// given columns as coordinates.
func columns3(a mat.Matrix, from, to int, cols [3]int, col color.Color) cloud {
	c := cloud{color: col}
	for r := from; r < to; r++ {
		c.pts = append(c.pts, [3]float64{a.At(r, cols[0]), a.At(r, cols[1]), a.At(r, cols[2])})
	}
	return c
}

// cloud is a set of points in three dimensions that have the same color.
type cloud struct {
	pts   [][3]float64
	color color.Color
}

var (
	green   = color.RGBA{G: 255, B: 51, A: 255}
	magenta = color.RGBA{R: 230, B: 255, A: 255}
)

var orange = color.RGBA{R: 255, G: 163, B: 25, A: 255}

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

// census holds the features in the census data. Each category of a feature that
// is not a number has its own column of x, which is one for the people in the
// category and otherwise zero.
type census struct {
	x      *mat.Dense
	column []int // The index in the requested features for each column of x.
	rich   []int // One for people with a salary of more than 50K, otherwise zero.
}

// readCensus returns the named features in the CSV file at path.
func readCensus(path string, numeric, categorical []string) census {
	f, err := os.Open(filepath.FromSlash(path))
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	records, err := csv.NewReader(f).ReadAll()
	if err != nil {
		log.Fatal(err)
	}
	header, records := records[0], records[1:]
	values := func(name string) []string {
		j := slices.Index(header, name)
		if j < 0 {
			log.Fatalf("no column %s in %s", name, path)
		}
		v := make([]string, len(records))
		for i, r := range records {
			v[i] = r[j]
		}
		return v
	}

	var d census
	var cols [][]float64
	for i, name := range numeric {
		col := make([]float64, len(records))
		for j, s := range values(name) {
			col[j], err = strconv.ParseFloat(s, 64)
			if err != nil {
				log.Fatal(err)
			}
		}
		cols = append(cols, col)
		d.column = append(d.column, i)
	}
	for i, name := range categorical {
		vals := values(name)
		for _, category := range slices.Compact(slices.Sorted(slices.Values(vals))) {
			cols = append(cols, indicators(vals, category))
			d.column = append(d.column, len(numeric)+i)
		}
	}
	d.x = mat.NewDense(len(records), len(cols), nil)
	for j, col := range cols {
		d.x.SetCol(j, col)
	}
	d.rich = make([]int, len(records))
	for i, v := range indicators(values("salary"), ">50K") {
		d.rich[i] = int(v)
	}
	return d
}

// indicators returns a one for each element of vals that is want, and a zero for
// each that is not.
func indicators(vals []string, want string) []float64 {
	dst := make([]float64, len(vals))
	for i, v := range vals {
		if v == want {
			dst[i] = 1
		}
	}
	return dst
}

// importances returns the part of the total decrease in Gini impurity that is
// due to each of the features.
func importances(n *node, features int) []float64 {
	imp := make([]float64, features)
	var walk func(n *node)
	walk = func(n *node) {
		if n.left == nil {
			return
		}
		imp[n.feature] += float64(n.samples())*n.gini() -
			float64(n.left.samples())*n.left.gini() -
			float64(n.right.samples())*n.right.gini()
		walk(n.left)
		walk(n.right)
	}
	walk(n)
	floats.Scale(1/floats.Sum(imp), imp)
	return imp
}

// barPlot returns a plot of the values in v against their indices.
func barPlot(v []float64, col color.Color, width vg.Length) *plot.Plot {
	bars, err := plotter.NewBarChart(plotter.Values(v), width)
	if err != nil {
		log.Fatal(err)
	}
	bars.Color = col
	bars.LineStyle.Width = 0
	p := plot.New()
	p.Add(bars)
	p.X.Min, p.X.Max = -1, float64(len(v)) // Leave room for the bars at the ends.
	return p
}

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}

// irisPlot returns a plot of columns i and j of the measurements of irises.
func irisPlot(meas *mat.Dense, i, j int) *plot.Plot {
	p := plot.New()
	for k, col := range []color.Color{green, magenta, orange} {
		p.Add(scatter(columns(meas, 50*k, 50*(k+1), i, j), col, 3.5, outlined{}))
	}
	return p
}

// columns returns the elements of rows from up to to of a, using columns i and j
// as the x and y values.
func columns(a mat.Matrix, from, to, i, j int) plotter.XYs {
	xy := make(plotter.XYs, 0, to-from)
	for r := from; r < to; r++ {
		xy = append(xy, plotter.XY{X: a.At(r, i), Y: a.At(r, j)})
	}
	return xy
}

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

// dotted returns a dotted black line.
func dotted(xy ...plotter.XY) *plotter.Line {
	l, err := plotter.NewLine(plotter.XYs(xy))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Width = 1.5
	l.LineStyle.Dashes = []vg.Length{1.5, 2}
	return l
}
