//go:generate bash -c "rm -f CH05_SEC05_1_GaussianMixtureModels*.png"
//go:generate gd -o CH05_SEC05_1_GaussianMixtureModels.md CH05_SEC05_1_GaussianMixtureModels.go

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
	"sort"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat/distmv"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	dogWave := readPixels("../DATA/dogData_w.mat", "dog_wave")
	catWave := readPixels("../DATA/catData_w.mat", "cat_wave")
	_, v := centeredSVD(dogWave, catWave)

	/*{md}
	Gonum provides the multivariate normal distribution in `distmv`, but not mixtures
	of them. The helper code below fits a mixture with the expectation maximization
	algorithm.

	The fit depends on where the algorithm starts. By default, scikit-learn starts
	from only one k-means clustering, and stops when the likelihood is changing
	slowly. Here the best
	result from 20 starts is used, each continued until the likelihood is constant.
	The AIC scores for more than one distribution are lower than those in the Python
	plots as a result, and there is little difference between using two, three or
	four.

	The signs of singular vectors are arbitrary, so the plots may be reversed along
	either axis when compared with other software.
	*/

	rnd := rand.New(rand.NewSource(1))
	rows, _ := v.Dims()
	dogCat := mat.NewDense(rows, 2, nil)
	dogCat.SetCol(0, mat.Col(nil, 1, v))
	dogCat.SetCol(1, mat.Col(nil, 3, v))
	model, logL := fitMixture(rnd, dogCat, 2, false)
	fmt.Printf("AIC = %.1f\n", aic(logL, 2, false))

	// The fourth mode has the opposite sign to that in the Python code, so extend
	// y in that direction.
	x := floats.Span(make([]float64, 50), -0.15, 0.25)
	y := floats.Span(make([]float64, 50), -0.25, 0.25)
	density := sample(x, y, func(x, y float64) float64 { return model.prob([]float64{x, y}) })
	// Contours need closer samples to be smooth where the two distributions meet.
	fine := sample(
		floats.Span(make([]float64, 300), -0.15, 0.25),
		floats.Span(make([]float64, 300), -0.25, 0.25),
		func(x, y float64) float64 { return model.prob([]float64{x, y}) },
	)

	p := dogCatPlot(v)
	levels := []float64{3, 7, 11, 15, 19, 23, 27, 31}
	p.Add(plotter.NewContour(fine, levels, nil))
	img := vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "Dogs (green) and cats (magenta)")

	/*{md}
	Gonum does not provide 3D plots, so the surfaces and the axes are drawn by
	plotters in the helper code below. There is no perspective, unlike in
	Matplotlib's 3D plots, and the parts of a surface that are behind others are
	hidden.
	*/

	img = vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	meshPlot(density, -20, 30).Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// AIC scores
	var plots []*plot.Plot
	for k := 1; k <= 4; k++ {
		model, logL := fitMixture(rnd, dogCat, k, true)
		density := sample(x, y, func(x, y float64) float64 { return model.prob([]float64{x, y}) })
		p := meshPlot(density, -20, 30)
		p.Title.Text = fmt.Sprintf("k = %d, AIC = %.1f", k, aic(logL, k, true))
		plots = append(plots, p)
	}
	img = vgimg.New(24*vg.Centimeter, 24*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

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

// mixture is a weighted sum of normal distributions.
type mixture struct {
	logWeights []float64
	normals    []*distmv.Normal
}

// logProbs returns the logarithms of the weighted densities of the normal
// distributions at pt.
func (m mixture) logProbs(pt []float64) []float64 {
	lp := make([]float64, len(m.normals))
	for i, n := range m.normals {
		lp[i] = m.logWeights[i] + n.LogProb(pt)
	}
	return lp
}

// prob returns the density of the mixture at pt.
func (m mixture) prob(pt []float64) float64 {
	return math.Exp(floats.LogSumExp(m.logProbs(pt)))
}

// fitMixture returns the mixture of k normal distributions that best fits the
// rows of x, and the logarithm of its likelihood. The covariances are diagonal
// matrices if diag is true.
//
// It uses the expectation maximization algorithm starting from clusters found by
// k-means. This only finds a local maximum of the likelihood, so the best result
// from several starts is returned.
func fitMixture(rnd *rand.Rand, x *mat.Dense, k int, diag bool) (best mixture, logL float64) {
	const (
		starts  = 20
		tol     = 1e-6
		maxIter = 10000
	)
	rows, _ := x.Dims()
	logL = math.Inf(-1)
	for range starts {
		// Each row has the probabilities that a point came from each normal.
		resp := mat.NewDense(rows, k, nil)
		labels, _ := assign(x, kMeans(rnd, x, k, 1))
		for i, l := range labels {
			resp.Set(i, l, 1)
		}

		prev := math.Inf(-1)
		for i := 0; ; i++ {
			if i == maxIter {
				log.Fatalf("no mixture found after %d iterations", maxIter)
			}
			m := maximize(x, resp, diag)
			var sum float64
			for i := range rows {
				lp := m.logProbs(x.RawRowView(i))
				total := floats.LogSumExp(lp)
				sum += total
				for j, v := range lp {
					resp.Set(i, j, math.Exp(v-total))
				}
			}
			if sum > logL {
				best, logL = m, sum
			}
			if sum-prev < tol {
				break
			}
			prev = sum
		}
	}
	return best, logL
}

// maximize returns the most likely mixture given the probabilities in resp that
// each row of x came from each normal.
func maximize(x, resp *mat.Dense, diag bool) mixture {
	rows, cols := x.Dims()
	_, k := resp.Dims()
	var m mixture
	for j := range k {
		w := mat.Col(nil, j, resp)
		sum := floats.Sum(w)
		mu := make([]float64, cols)
		for i, w := range w {
			floats.AddScaled(mu, w/sum, x.RawRowView(i))
		}
		dev := mat.NewDense(rows, cols, nil)
		dev.Apply(func(i, l int, v float64) float64 { return math.Sqrt(w[i]) * (v - mu[l]) }, x)
		var cov mat.SymDense
		cov.SymOuterK(1/sum, dev.T())
		for i := range cols {
			cov.SetSym(i, i, cov.At(i, i)+1e-6) // Prevent collapse onto a point.
			for l := range i {
				if diag {
					cov.SetSym(i, l, 0)
				}
			}
		}
		n, ok := distmv.NewNormal(mu, &cov, nil)
		if !ok {
			log.Fatal("covariance is not positive definite")
		}
		m.logWeights = append(m.logWeights, math.Log(sum/float64(rows)))
		m.normals = append(m.normals, n)
	}
	return m
}

// kMeans returns the centers of k clusters of the rows of x, one in each row. It
// uses Lloyd's algorithm from the given number of starting points, and returns
// the centers with the smallest sum of squared distances to the rows.
func kMeans(rnd *rand.Rand, x *mat.Dense, k, starts int) *mat.Dense {
	var best *mat.Dense
	least := math.Inf(1)
	for range starts {
		centers := spread(rnd, x, k)
		prev := math.Inf(1)
		for {
			labels, sum := assign(x, centers)
			if sum >= prev {
				break
			}
			prev = sum
			moveCenters(centers, x, labels)
		}
		if prev < least {
			least, best = prev, centers
		}
	}
	return best
}

// spread returns k rows of x chosen at random by the k-means++ method. The
// probability of choosing a row is proportional to the square of its distance
// from the nearest row that has already been chosen.
func spread(rnd *rand.Rand, x *mat.Dense, k int) *mat.Dense {
	rows, cols := x.Dims()
	centers := mat.NewDense(k, cols, nil)
	centers.SetRow(0, x.RawRowView(rnd.Intn(rows)))
	cum := make([]float64, rows)
	for i := 1; i < k; i++ {
		chosen := centers.Slice(0, i, 0, cols).(*mat.Dense)
		for j := range cum {
			_, d := nearest(chosen, x.RawRowView(j))
			cum[j] = d * d
		}
		floats.CumSum(cum, cum)
		j := sort.SearchFloat64s(cum, (1-rnd.Float64())*cum[rows-1])
		centers.SetRow(i, x.RawRowView(j))
	}
	return centers
}

// assign returns the index of the center nearest to each row of x, and the sum
// of the squared distances to them.
func assign(x, centers *mat.Dense) (labels []int, sum float64) {
	rows, _ := x.Dims()
	labels = make([]int, rows)
	for i := range labels {
		var d float64
		labels[i], d = nearest(centers, x.RawRowView(i))
		sum += d * d
	}
	return labels, sum
}

// nearest returns the index of the row of centers nearest to pt, and its
// distance.
func nearest(centers *mat.Dense, pt []float64) (idx int, dist float64) {
	dist = math.Inf(1)
	rows, _ := centers.Dims()
	for i := range rows {
		d := floats.Distance(centers.RawRowView(i), pt, 2)
		if d < dist {
			idx, dist = i, d
		}
	}
	return idx, dist
}

// moveCenters sets each row of centers to the mean of the rows of x that have
// its index as their label. Centers without any rows are not moved.
func moveCenters(centers, x *mat.Dense, labels []int) {
	k, cols := centers.Dims()
	for i := range k {
		sum := make([]float64, cols)
		var n float64
		for j, l := range labels {
			if l == i {
				floats.Add(sum, x.RawRowView(j))
				n++
			}
		}
		if n != 0 {
			floats.ScaleTo(centers.RawRowView(i), 1/n, sum)
		}
	}
}

// aic returns the Akaike information criterion for a mixture of k normal
// distributions in two dimensions.
func aic(logL float64, k int, diag bool) float64 {
	params := 6*k - 1 // Weights, which sum to one, means and covariances.
	if diag {
		params = 5*k - 1
	}
	return 2*float64(params) - 2*logL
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

var _ plotter.GridXYZ = grid{}

func (g grid) Dims() (c, r int)   { return len(g.x), len(g.y) }
func (g grid) Z(c, r int) float64 { return g.z.At(r, c) }
func (g grid) X(c int) float64    { return g.x[c] }
func (g grid) Y(r int) float64    { return g.y[r] }

// dogCatPlot returns a plot of columns 1 and 3 of v, with dogs in green and cats
// in magenta.
func dogCatPlot(v *mat.Dense) *plot.Plot {
	p := plot.New()
	p.Add(
		scatter(columns(v, 0, 80, 1, 3), green, 3.5, outlined{}),
		scatter(columns(v, 80, 160, 1, 3), magenta, 3.5, outlined{}),
	)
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

// meshPlot returns a plot of f as a mesh seen from the given azimuth and
// elevation.
func meshPlot(f grid, azim, elev float64) *plot.Plot {
	lo, hi := mat.Min(f.z), mat.Max(f.z)
	v := view{
		min:  [3]float64{f.x[0], f.y[0], lo},
		max:  [3]float64{f.x[len(f.x)-1], f.y[len(f.y)-1], hi + (hi-lo)/20},
		azim: azim, elev: elev,
	}
	p := plot.New()
	p.HideAxes()
	p.Add(frame{v}, mesh{view: v, f: f})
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

// mesh is a plotter that draws f as a surface made of white four-sided patches
// with black edges.
type mesh struct {
	view
	f grid
}

var _ plot.Plotter = mesh{}

func (m mesh) Plot(c draw.Canvas, p *plot.Plot) {
	trX, trY := p.Transforms(&c)

	type patch struct {
		corners []vg.Point
		near    float64
	}
	var patches []patch
	for i := range m.f.y[1:] {
		for j := range m.f.x[1:] {
			var pa patch
			for _, corner := range [][2]int{{i, j}, {i, j + 1}, {i + 1, j + 1}, {i + 1, j}} {
				at, near := m.project([3]float64{m.f.x[corner[1]], m.f.y[corner[0]], m.f.z.At(corner[0], corner[1])})
				pa.corners = append(pa.corners, vg.Point{X: trX(at.X), Y: trY(at.Y)})
				pa.near += near
			}
			patches = append(patches, pa)
		}
	}

	// Work towards the viewer so that nearer parts are drawn over farther parts.
	slices.SortFunc(patches, func(a, b patch) int { return cmp.Compare(a.near, b.near) })
	edge := draw.LineStyle{Color: color.Black, Width: vg.Points(0.4)}
	for _, pa := range patches {
		c.FillPolygon(color.White, pa.corners)
		c.StrokeLines(edge, append(pa.corners, pa.corners[0]))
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
