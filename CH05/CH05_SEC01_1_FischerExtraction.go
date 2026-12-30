//go:generate bash -c "rm -f CH05_SEC01_1_FischerExtraction*.png"
//go:generate gd -o CH05_SEC01_1_FischerExtraction.md CH05_SEC01_1_FischerExtraction.go

package main

import (
	"bufio"
	"cmp"
	"compress/zlib"
	"encoding/binary"
	"image"
	"image/color"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/kortschak/gd/show"
	drawimg "golang.org/x/image/draw"

	"gonum.org/v1/gonum/floats"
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
	/*{md}
	Gonum does not provide 3D plots, so the axes are drawn by a plotter in the
	helper code below and the points are projected onto the plane of the plot. There
	is no perspective, unlike in Matplotlib's 3D plots.
	*/

	meas := readFloats("../DATA/fisheriris.mat", "meas")
	iris := cloudPlot(3, draw.CircleGlyph{},
		columns3(meas, 0, 50, [3]int{0, 1, 3}, color.RGBA{G: 128, A: 255}),           // setosa
		columns3(meas, 50, 100, [3]int{0, 1, 3}, color.RGBA{R: 191, B: 191, A: 255}), // versicolor
		columns3(meas, 100, 150, [3]int{0, 1, 3}, color.RGBA{R: 255, A: 255}),        // virginica
	)
	img := vgimg.New(16*vg.Centimeter, 16*vg.Centimeter)
	iris.Draw(draw.New(img))
	show.PNG(img.Image(), "", "Sepal length, sepal width and petal width of irises")

	dog := readPixels("../DATA/dogData.mat", "dog")
	cat := readPixels("../DATA/catData.mat", "cat")
	dogWave := readPixels("../DATA/dogData_w.mat", "dog_wave")
	catWave := readPixels("../DATA/catData_w.mat", "cat_wave")
	u, v := centeredSVD(dog, cat)
	u2, v2 := centeredSVD(dogWave, catWave)

	/*{md}
	The images are held with their columns end to end. The Python code reshapes them
	as though their rows were, so it shows them reversed from left to right. That is
	corrected here.

	The signs of singular vectors are arbitrary. A mode may have light and dark
	exchanged, and its bars and points may be reversed, when compared with other
	software.
	*/

	show.PNG(drawImages(u, 2), "", "First four modes of the images")
	show.PNG(drawLoadings(v), "", "Loadings of the images on the first four modes")
	show.PNG(drawImages(dogWave, 1), "", "Wavelet transforms of the first four dogs")
	show.PNG(drawImages(u2, 1), "", "First four modes of the wavelet transforms")
	show.PNG(drawLoadings(v2), "", "Loadings of the wavelet transforms on the first four modes")

	/*{md}
	These are the distributions of the loadings on the first four modes for dogs
	(blue) and cats (orange), of the images on the left and of their wavelet
	transforms on the right.
	*/

	bins := floats.Span(make([]float64, 20), -0.25, 0.25)
	var plots []*plot.Plot
	for j := range 4 {
		for _, v := range []*mat.Dense{v, v2} {
			p := plot.New()
			col := mat.Col(nil, j, v)
			p.Add(histogram(bins, col[:80], mplBlue), histogram(bins, col[80:], mplOrange))
			plots = append(plots, p)
		}
	}
	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")

	// Loadings on the first three modes, dogs in red and cats in blue
	plots = nil
	for _, v := range []*mat.Dense{v, v2} {
		plots = append(plots, cloudPlot(2.5, draw.CircleGlyph{},
			columns3(v, 0, 80, [3]int{0, 1, 2}, color.RGBA{R: 255, A: 255}),
			columns3(v, 80, 160, [3]int{0, 1, 2}, color.RGBA{B: 255, A: 255}),
		))
	}
	img = vgimg.New(28*vg.Centimeter, 14*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "Images (left) and wavelet transforms (right)")

	show.PNG(collage(dog, 4, 5), "", "Dogs")
	show.PNG(collage(cat, 4, 5), "", "Cats")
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

// columns3 returns a cloud of the points in rows from up to to of a, using the
// given columns as coordinates.
func columns3(a mat.Matrix, from, to int, cols [3]int, col color.Color) cloud {
	c := cloud{color: col}
	for r := from; r < to; r++ {
		c.pts = append(c.pts, [3]float64{a.At(r, cols[0]), a.At(r, cols[1]), a.At(r, cols[2])})
	}
	return c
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

// drawImages draws the images in the first four columns of a, keeping one of
// every step rows and columns of each.
func drawImages(a *mat.Dense, step int) image.Image {
	var plots []*plot.Plot
	for j := range 4 {
		plots = append(plots, heatMap(square(mat.Col(nil, j, a), step)))
	}
	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	return img.Image()
}

// heatMap returns a plot of the elements of a with the first row at the top.
func heatMap(a mat.Matrix) *plot.Plot {
	colors := moreland.BlackBody().Palette(256).Colors()
	lo, hi := mat.Min(a), mat.Max(a)
	r, c := a.Dims()
	img := image.NewRGBA(image.Rect(0, 0, c, r))
	for i := range r {
		for j := range c {
			img.Set(j, i, colors[int(255*(a.At(i, j)-lo)/(hi-lo))])
		}
	}
	p := plot.New()
	p.HideAxes()
	// Enlarge the image first, since pixels are blurred when it is drawn.
	p.Add(plotter.NewImage(scaled(img, 640), 0, 0, float64(c), float64(r)))
	return p
}

// square returns the square image held in the column-major pixels in v, keeping
// one of every step rows and columns.
func square(v []float64, step int) *mat.Dense {
	n := int(math.Sqrt(float64(len(v))))
	dst := mat.NewDense(n/step, n/step, nil)
	dst.Apply(func(i, j int, _ float64) float64 { return v[j*step*n+i*step] }, dst)
	return dst
}

// drawLoadings draws the first four columns of v.
func drawLoadings(v *mat.Dense) image.Image {
	var plots []*plot.Plot
	for j := range 4 {
		plots = append(plots, barPlot(mat.Col(nil, j, v), mplBlue, 2))
	}
	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 1, plots...)
	return img.Image()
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

// histogram returns a line showing the number of values in v that are in each of
// the bins centered on the elements of centers, which must be evenly spaced.
func histogram(centers, v []float64, col color.Color) *plotter.Line {
	width := centers[1] - centers[0]
	n := len(centers)
	edges := floats.Span(make([]float64, n+1), centers[0]-width/2, centers[n-1]+width/2)
	v = slices.DeleteFunc(slices.Sorted(slices.Values(v)), func(v float64) bool {
		return v < edges[0] || edges[n] <= v
	})
	return line(centers, stat.Histogram(nil, edges, v, nil), col)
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

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}

var mplOrange = color.RGBA{R: 255, G: 127, B: 14, A: 255}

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

// collage returns the first images in a, which are in its columns, arranged in
// rows of cols images.
func collage(a *mat.Dense, rows, cols int) image.Image {
	const n = 32
	dst := mat.NewDense(rows*n, cols*n, nil)
	for i := range rows * cols {
		r, c := i/cols*n, i%cols*n
		dst.Slice(r, r+n, c, c+n).(*mat.Dense).Copy(square(mat.Col(nil, i, a), 2))
	}
	return scaled(grayImage(dst, mat.Min(dst), mat.Max(dst)), 640)
}

// grayImage returns a rendered as an image with min shown as black and max as
// white. Values outside this range are clamped.
func grayImage(a mat.Matrix, min, max float64) image.Image {
	r, c := a.Dims()
	img := image.NewGray(image.Rect(0, 0, c, r))
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			v := 255 * (a.At(i, j) - min) / (max - min)
			img.SetGray(j, i, color.Gray{Y: uint8(math.Min(math.Max(0, v), 255))})
		}
	}
	return img
}

func scaled(img image.Image, max int) image.Image {
	rect := img.Bounds()
	dx, dy := rect.Dx(), rect.Dy()
	switch {
	case dx < dy:
		dx, dy = dx*max/dy, max
	case dy < dx:
		dx, dy = max, dy*max/dx
	default:
		dx, dy = max, max
	}
	scaled := image.NewRGBA(image.Rect(0, 0, dx, dy))
	drawimg.NearestNeighbor.Scale(scaled, scaled.Bounds(), img, rect, drawimg.Over, nil)
	return scaled
}
