//go:generate bash -c "rm -f CH01_SEC09_Tensor*.gif CH01_SEC09_Tensor*.png"
//go:generate gd -o CH01_SEC09_Tensor.md CH01_SEC09_Tensor.go

package main

import (
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"log"
	"math"
	"os"

	drawimg "golang.org/x/image/draw"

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
	x := steps(-5, 0.1, 101)
	y := steps(-6, 0.1, 121)
	t := steps(0, 0.1, 316)

	a := newTensor(len(y), len(x), len(t))
	for i, y := range y {
		for j, x := range x {
			for k, t := range t {
				a.set(i, j, k, math.Exp(-(x*x+0.5*y*y))*math.Cos(2*t)+
					math.Tanh(x)/math.Cosh(x)*math.Exp(-0.2*y*y)*math.Sin(t))
			}
		}
	}

	/*{md}
	The movie repeats, so it only has the frames for one period, 2π, rather than
	all five. The `show` package does not have a function for animated images, so
	write the movie to a file and link to it.
	*/

	colors := heatColors()
	var movie gif.GIF
	for k := 0; t[k] < 2*math.Pi; k++ {
		addFrame(&movie, heatMap(x, y, a.slice(k), colors), colors)
	}
	const name = "CH01_SEC09_Tensor.gif"
	writeGIF(name, &movie)
	show.Markdown("> ![](" + name + ")\n")

	var frames []*plot.Plot
	for j := 1; j <= 8; j++ {
		p := heatMap(x, y, a.slice(8*j-3), colors)
		p.HideAxes()
		frames = append(frames, p)
	}
	img := vgimg.New(24*vg.Centimeter, 15*vg.Centimeter)
	drawTiles(draw.New(img), 4, frames...)
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum does not provide tensor factorizations, so the `parafac` function in the
	helper code below stands in for TensorLy's. The data is the sum of two products
	of functions of y, x and t, so two components reproduce it. The order and signs
	of the components are arbitrary. As in the Python plots, the vectors for x and t
	have a length of one, and those for y hold the size of the component.
	*/

	factors, relErr := parafac(a, 2)
	fmt.Println("Relative error:", relErr)

	var plots []*plot.Plot
	for i, axis := range []struct {
		name   string
		values []float64
	}{{"y", y}, {"x", x}, {"t", t}} {
		p := plot.New()
		p.X.Label.Text = axis.name
		p.Add(
			line(axis.values, mat.Col(nil, 0, factors[i]), color.RGBA{R: 31, G: 119, B: 180, A: 255}),
			line(axis.values, mat.Col(nil, 1, factors[i]), color.RGBA{R: 255, G: 127, B: 14, A: 255}),
		)
		plots = append(plots, p)
	}
	img = vgimg.New(18*vg.Centimeter, 20*vg.Centimeter)
	drawTiles(draw.New(img), 1, plots...)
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

// tensor is a three-dimensional array.
type tensor struct {
	dims [3]int
	// unfolded holds the elements as a matrix for each dimension. That dimension
	// gives the row, and the other two in order give the column.
	unfolded [3]*mat.Dense
}

func newTensor(i, j, k int) tensor {
	return tensor{
		dims: [3]int{i, j, k},
		unfolded: [3]*mat.Dense{
			mat.NewDense(i, j*k, nil),
			mat.NewDense(j, i*k, nil),
			mat.NewDense(k, i*j, nil),
		},
	}
}

func (t tensor) set(i, j, k int, v float64) {
	t.unfolded[0].Set(i, j*t.dims[2]+k, v)
	t.unfolded[1].Set(j, i*t.dims[2]+k, v)
	t.unfolded[2].Set(k, i*t.dims[1]+j, v)
}

// slice returns the matrix of elements that have k as their last index. It
// shares memory with t and must not be changed.
func (t tensor) slice(k int) *mat.Dense {
	return mat.NewDense(t.dims[0], t.dims[1], t.unfolded[2].RawRowView(k))
}

// heatColors returns colors from black through red and yellow to white, for
// values from -1 to 1.
func heatColors() palette.Palette {
	colors := moreland.BlackBody()
	colors.SetMin(-1)
	colors.SetMax(1)
	return colors.Palette(240)
}

// addFrame adds p to movie.
func addFrame(movie *gif.GIF, p *plot.Plot, colors palette.Palette) {
	c := vgimg.New(10*vg.Centimeter, 10*vg.Centimeter)
	p.Draw(draw.New(c))

	pal := color.Palette(colors.Colors())
	for i := 0; i < 16; i++ { // Grays for the text.
		pal = append(pal, color.Gray{Y: uint8(17 * i)})
	}
	img := c.Image()
	frame := image.NewPaletted(img.Bounds(), pal)
	drawimg.Draw(frame, frame.Bounds(), img, img.Bounds().Min, drawimg.Src)
	movie.Image = append(movie.Image, frame)
	movie.Delay = append(movie.Delay, 5) // Hundredths of a second.
}

// heatMap returns a plot of the values in z, which has a row for each y and a
// column for each x. Values beyond -1 and 1 have the first and last colors.
func heatMap(x, y []float64, z *mat.Dense, colors palette.Palette) *plot.Plot {
	p := plot.New()
	h := plotter.NewHeatMap(grid{x: x, y: y, z: z}, colors)
	h.Min, h.Max = -1, 1
	h.Underflow = colors.Colors()[0]
	h.Overflow = colors.Colors()[len(colors.Colors())-1]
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

func writeGIF(path string, g *gif.GIF) {
	f, err := os.Create(path)
	if err != nil {
		log.Fatal(err)
	}
	err = gif.EncodeAll(f, g)
	if err != nil {
		log.Fatal(err)
	}
	err = f.Close()
	if err != nil {
		log.Fatal(err)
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

// parafac returns the factors of the canonical polyadic decomposition of a with
// the given rank, found by alternating least squares, and the size of the error
// relative to a. Each element of a is approximated by
//
//	a[i,j,k] = sum_r factors[0][i,r] * factors[1][j,r] * factors[2][k,r]
//
// See section 3.4 of Kolda and Bader https://doi.org/10.1137/07070111X.
func parafac(a tensor, rank int) (factors [3]*mat.Dense, relErr float64) {
	const (
		tol     = 1e-10
		maxIter = 1000
	)

	// Start with the leading left singular vectors of the unfolded tensor.
	for n, x := range a.unfolded {
		var gram mat.Dense
		gram.Mul(x, x.T())
		dim := a.dims[n]
		var eig mat.EigenSym
		ok := eig.Factorize(mat.NewSymDense(dim, gram.RawMatrix().Data), true)
		if !ok {
			log.Fatal("failed to factorize matrix")
		}
		var v mat.Dense
		eig.VectorsTo(&v)
		factors[n] = mat.DenseCopyOf(v.Slice(0, dim, dim-rank, dim))
	}

	norm := mat.Norm(a.unfolded[0], 2)
	prev := math.Inf(1)
	for i := 0; i < maxIter; i++ {
		// Find the least squares solution for each factor with the others fixed.
		for n, x := range a.unfolded {
			b, c := factors[(n+1)%3], factors[(n+2)%3]
			if n == 1 {
				b, c = c, b
			}
			var gramB, gramC, xkr, sol mat.Dense
			gramB.Mul(b.T(), b)
			gramC.Mul(c.T(), c)
			gramB.MulElem(&gramB, &gramC)
			xkr.Mul(x, khatriRao(b, c))
			err := sol.Solve(&gramB, xkr.T())
			if err != nil {
				log.Fatal(err)
			}
			factors[n].Copy(sol.T())
			if n != 0 {
				normalize(factors[n])
			}
		}

		// The first factor is out of step with the others, which have changed
		// since it was found, unless the solution has converged.
		var diff mat.Dense
		diff.Mul(factors[0], khatriRao(factors[1], factors[2]).T())
		diff.Sub(a.unfolded[0], &diff)
		relErr = mat.Norm(&diff, 2) / norm
		if math.Abs(prev-relErr) < tol {
			return factors, relErr
		}
		prev = relErr
	}
	log.Fatalf("no solution found after %d iterations", maxIter)
	return factors, 0
}

// khatriRao returns the matrix with columns that are the Kronecker products of
// the columns of a and b.
func khatriRao(a, b *mat.Dense) *mat.Dense {
	ra, cols := a.Dims()
	rb, _ := b.Dims()
	dst := mat.NewDense(ra*rb, cols, nil)
	for i := 0; i < ra; i++ {
		for j := 0; j < rb; j++ {
			floats.MulTo(dst.RawRowView(i*rb+j), a.RawRowView(i), b.RawRowView(j))
		}
	}
	return dst
}

// normalize scales the columns of a to a length of one.
func normalize(a *mat.Dense) {
	_, cols := a.Dims()
	for j := 0; j < cols; j++ {
		col := mat.Col(nil, j, a)
		floats.Scale(1/floats.Norm(col, 2), col)
		a.SetCol(j, col)
	}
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
